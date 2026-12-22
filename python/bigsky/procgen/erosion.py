"""Landscapes shaped by uplift, rivers and creep.

``Drainage`` routes water over a grid so that every cell reaches an outlet. ``evolve`` solves the stream-power law
``dh/dt = U - K A^m S + D lap(h)`` on it, coarse grid first, and ``shape`` adds what a climate leaves behind: valley
fill, terraces, fans, moraines, strata, lakes and a coast. ``refine`` cuts hollows and gullies into a finer copy of
a landscape without moving its hills.

Everything that would loop over cells in flow order is a recursion along the flow tree instead,
``h[i] = f(h[receiver[i]])``, and is solved by composing it with itself until every path has reached its root.
Grids are north-up with square cells. Drainage area is in square metres, and time is scaled so that K is 1.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

from .geometry import fractal_noise, lerp, rng_for, rotate, smoothstep

M = 0.45  # exponent of drainage area. The exponent of slope is 1, which keeps the implicit step linear
_STEPS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
FALL = 1e-5  # least fall of conditioned ground, in metres per metre


def at_once(job, parts) -> list:
    """``job`` of every part, on several threads. NumPy lets go of the interpreter in the loops that take the time."""
    parts = list(parts)
    # The threads end with the call, as a pool left open would hang a process forked from this one.
    with ThreadPoolExecutor(max(1, min(len(parts), os.process_cpu_count() or 1, 8))) as pool:
        return list(pool.map(job, parts))


# Smooth fields on regular grids ---------------------------------------------------


def _weights(at: np.ndarray, count: int) -> sparse.csr_matrix:
    """Cubic B-spline weights of ``count`` knots, one row per position."""
    at = np.asarray(at, dtype=float)
    first = np.floor(at).astype(int)
    t = at - first
    w = np.stack([(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3], 1) / 6
    knots = np.clip(first[:, None] + np.arange(-1, 3), 0, count - 1)
    return sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(len(at)), 4), knots.ravel())), shape=(len(at), count))


def _spread(knots: np.ndarray, rows, cols) -> np.ndarray:
    return (_weights(cols, knots.shape[1]) @ (_weights(rows, knots.shape[0]) @ knots).T).T


def cubic(z: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Cubic spline samples of ``z`` at every pair of a row and a column position."""
    # The spline runs on past the border along its last slope, where a mirrored one would level off.
    knots = np.pad(z, 6, mode="reflect", reflect_type="odd")
    for axis in (0, 1):
        knots = ndimage.spline_filter1d(knots, 3, axis, mode="mirror")
    return _spread(knots, np.asarray(rows) + 6, np.asarray(cols) + 6)


def noise(rng, x: np.ndarray, y: np.ndarray, wavelength: float, octaves: int = 4, gain: float = 0.5) -> np.ndarray:
    """``fractal_noise`` for the grid spanned by two axes, many times faster."""
    total, amplitude, power = 0.0, 1.0, 0.0
    for _ in range(octaves):
        at = [np.abs(axis - axis[0]) / wavelength + 1 + shift for axis, shift in zip((y, x), rng.random(2))]
        knots = rng.normal(size=[int(a.max()) + 4 for a in at])
        total = total + amplitude * 2.1 * _spread(knots, *at)
        power += amplitude**2
        amplitude *= gain
        wavelength *= 0.5
    return total / math.sqrt(power)


def _coarsely(make, x: np.ndarray, y: np.ndarray, detail: float) -> np.ndarray:
    """``make(X, Y)`` for a field with nothing finer than ``detail``, computed on no more points than that needs."""
    n = [max(8, min(len(a), int(np.ptp(a) / detail * 5) + 2)) for a in (y, x)]
    X, Y = np.meshgrid(np.linspace(x[0], x[-1], n[1]), np.linspace(y[0], y[-1], n[0]))
    return cubic(make(X, Y), np.linspace(0, n[0] - 1, len(y)), np.linspace(0, n[1] - 1, len(x)))


def blur(z: np.ndarray, sigma: float, truncate: float = 3.5) -> np.ndarray:
    """A Gaussian filter that thins the grid first where ``sigma``, in samples, is wide."""
    stride = int(sigma / 3)
    if stride < 2:
        return ndimage.gaussian_filter(z, sigma, mode="nearest", truncate=truncate)
    n = [-(-size // stride) for size in z.shape]
    padded = np.pad(z, [(0, k * stride - size) for k, size in zip(n, z.shape)], mode="edge")
    small = padded.reshape(n[0], stride, n[1], stride).mean((1, 3))
    small = ndimage.gaussian_filter(small, math.sqrt(max(sigma**2 - stride**2 / 12, 0)) / stride, mode="nearest", truncate=truncate)
    return cubic(small, *((np.arange(size) + 0.5) / stride - 0.5 for size in z.shape))


# Drainage -----------------------------------------------------------------------


def _roots(to: np.ndarray) -> np.ndarray:
    """The end of the path from each cell."""
    while True:
        far = to[to]
        if np.array_equal(far, to):
            return to
        to = far


class Drainage:
    """Where the water of each cell goes.

    ``receiver`` holds the flat index of the next cell downhill and ``run`` the distance to it. Outlets receive
    themselves. Water in a closed hollow leaves over its lowest rim, along the path that a breach would take.
    ``bias`` makes single directions a little steeper, cell by cell, which hides the eight directions of the grid.
    """

    def __init__(self, z: np.ndarray, cell: float, outlets: np.ndarray, bias: np.ndarray | None = None):
        self.shape, self.cell = z.shape, cell
        rows, cols = z.shape
        flat, n = z.ravel(), z.size
        index = np.arange(n)
        padded = np.pad(z, 1, constant_values=np.inf)
        way = np.empty(z.shape, np.int8)
        for top in range(0, rows, 64):  # in bands that fit the cache
            band = slice(top, min(top + 64, rows))
            here = z[band]
            best, choice = np.zeros(here.shape), np.full(here.shape, -1, np.int8)
            fall, better = np.empty(here.shape), np.empty(here.shape, bool)
            for k, (j, i) in enumerate(_STEPS):
                np.subtract(here, padded[1 + j + band.start : 1 + j + band.stop, 1 + i : 1 + i + cols], out=fall)
                if i and j:
                    fall *= math.sqrt(0.5)
                if bias is not None:
                    fall *= bias[k][band]
                np.greater(fall, best, out=better)
                np.copyto(best, fall, where=better)
                np.copyto(choice, k, where=better)
            way[band] = choice
        way[outlets] = -1
        offsets = np.array([j * cols + i for j, i in _STEPS] + [0])
        to = index + offsets[way.ravel()]
        root = _roots(to)
        self._drain_hollows(flat, to, root, outlets.ravel())
        self.receiver = to
        gone = np.abs(to - index)
        self.run = np.where(gone == 0, 0.0, np.where((gone == 1) | (gone == cols), cell, cell * math.sqrt(2)))
        # Where 1, 2, 4, ... steps lead. One cell past the end of the grid takes every path that has run out.
        step = np.append(np.where(gone == 0, n, to), n)
        self.leaps = []
        while (step[:-1] != n).any():
            self.leaps.append(step)
            step = step[step]

    def _drain_hollows(self, z, to, root, outlets):
        """Turn the flow of every hollow round so that it leaves over the lowest rim on the way to an outlet."""
        pits = np.flatnonzero((to == np.arange(z.size)) & ~outlets)
        if not pits.size:
            return
        # Hollows are numbered from 1, and all ground that already drains is basin 0.
        number = np.zeros(z.size, np.int64)
        number[pits] = np.arange(1, pits.size + 1)
        basin = number[root]
        rows, cols = self.shape
        grid = basin.reshape(self.shape)
        ends = []
        for j, i in ((0, 1), (1, 0), (1, 1), (1, -1)):  # each pair of neighbours once
            here, there = grid[: rows - j, max(0, -i) : cols - max(0, i)], grid[j:, max(0, i) : cols - max(0, -i)]
            r, c = np.nonzero(here != there)
            start = r * cols + c + max(0, -i)
            ends.append((start, start + j * cols + i))
        a, b = (np.concatenate(e) for e in zip(*ends))
        swap = basin[a] > basin[b]
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        height = np.maximum(z[a], z[b])
        # The lowest rim of each pair of basins, then the tree of rims that floods least on the way out.
        size = pits.size + 1
        order = np.lexsort((b, a, height, basin[b], basin[a]))
        key = basin[a][order] * size + basin[b][order]
        first = order[np.concatenate([[True], key[1:] != key[:-1]])]
        a, b, height = a[first], b[first], height[first]
        rank = np.empty(len(height))
        rank[np.argsort(height, kind="stable")] = np.arange(1, len(height) + 1)
        graph = sparse.csr_matrix((rank, (basin[a], basin[b])), shape=(size, size))
        tree = minimum_spanning_tree(graph)
        visited, parent = breadth_first_order(tree, 0, directed=False)
        if len(visited) < size:
            raise ValueError("Every part of a landscape needs an outlet")
        rim_of = sparse.csr_matrix((np.arange(1, len(a) + 1), (basin[a], basin[b])), shape=(size, size))
        child = visited[1:]
        above = parent[child]
        rim = np.asarray(rim_of[np.minimum(child, above), np.maximum(child, above)]).ravel() - 1
        inside, beyond = np.where(basin[a[rim]] == child, a[rim], b[rim]), np.where(basin[a[rim]] == child, b[rim], a[rim])
        # Reverse the path from the rim down to the pit of each hollow.
        at, back = inside, beyond
        while at.size:
            ahead = to[at]
            to[at] = back
            go = ahead != at
            at, back = ahead[go], at[go]

    def accumulate(self, amount) -> np.ndarray:
        """The sum of ``amount`` over everything that drains through each cell, itself included."""
        n = self.receiver.size
        total = np.append(np.broadcast_to(np.asarray(amount, dtype=float), self.shape), 0.0)
        for step in self.leaps:
            total += np.bincount(step, total, n + 1)
            total[n] = 0
        return total[:n].reshape(self.shape)

    def relax(self, z: np.ndarray, factor: np.ndarray) -> np.ndarray:
        """Solve ``h = (z + factor h[receiver]) / (1 + factor)``, an implicit step of the stream-power law."""
        weight = np.append(np.where(self.run > 0, factor.ravel() / (1 + factor.ravel()), 0.0), 0.0)
        level = np.append(z, 0.0) * (1 - weight)
        for step in self.leaps:
            level += weight * level[step]
            weight *= weight[step]
        return level[:-1].reshape(self.shape)

    def _bounded(self, z: np.ndarray, rise: np.ndarray, pick, never: float) -> np.ndarray:
        level, rise = np.append(z, never), np.append(rise, 0.0)
        for step in self.leaps:
            level = pick(level, level[step] + rise)
            rise = rise + rise[step]
        return level[:-1].reshape(self.shape)

    def fill(self, z: np.ndarray, fall: float = FALL) -> np.ndarray:
        """Raise what lies below its receiver, so that no hollow is left."""
        return self._bounded(z, fall * self.run, np.maximum, -np.inf)

    def breach(self, z: np.ndarray, deepest) -> np.ndarray:
        """Cut the way out of each hollow through its rim where that takes a cut of at most ``deepest`` metres."""
        n = z.size
        low = np.append(z, np.inf)
        for step in self.leaps:
            donor = low.copy()
            np.minimum.at(low, step, donor)
            low[n] = np.inf
        low = low[:n].reshape(self.shape)
        return np.where((z - low < deepest) & (self.run.reshape(self.shape) > 0), low, z)

    def rest(self, z: np.ndarray, grade) -> np.ndarray:
        """Lower what stands steeper than ``grade`` above its receiver, as loose rock comes to rest."""
        return self._bounded(z, np.broadcast_to(grade, self.shape).ravel() * self.run, np.minimum, np.inf)


def _incision(area: np.ndarray, creep: float) -> np.ndarray:
    """Area^M less a threshold, so that slopes shorter than ``creep`` stay free of rills."""
    return np.maximum(area**M - creep ** (2 * M), 0)


def edge(shape) -> np.ndarray:
    """The border of a grid."""
    out = np.zeros(shape, bool)
    out[[0, -1]] = out[:, [0, -1]] = True
    return out


def pits(z: np.ndarray, outlets: np.ndarray) -> int:
    """Cells that are no outlet and have no lower neighbour."""
    low = ndimage.minimum_filter(z, footprint=np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]), mode="nearest")
    return int(((low >= z) & ~outlets).sum())


def direction_bias(rng, shape, spread: float = 0.45) -> np.ndarray:
    return rng.uniform(1 - spread, 1 + spread, (len(_STEPS), *shape)).astype(np.float32)


# Climates -----------------------------------------------------------------------


@dataclass(frozen=True)
class Climate:
    """What shapes the land of a place. Lengths and heights are in metres, slopes in metres per metre."""

    name: str
    steepness: float  # channel slope times (drainage area)^M where the land rises fastest
    lowland: float  # the share of that left where it rises slowest
    creep: float  # hillslope length over which creep beats runoff
    repose: float  # steepest slope of loose rock
    inflow_km2: tuple[float, float]  # catchment of the river that enters from beyond the region
    alluvium: float  # depth of valley fill where 100 km2 drain
    terraces: tuple[tuple[float, float], ...] = ()  # height above the valley floor and share of the relief kept on the tread
    grain: float = 0.0  # share of the uplift arranged in parallel ranges
    fault: float = 0.0  # share of the region that is basin below a range front
    strata: float = 0.0  # thickness of a cliff-forming bed
    moraines: int = 0
    ice: float = 0.0  # height of drumlins and depth of kettles
    drowned: float = 0.0  # rise of the sea into the valleys
    sea: float = 0.0  # share of the region below the sea before that
    dunes: float = 0.0
    # Rivers
    channel_km2: float = 0.15  # catchment that keeps a channel open
    width: float = 3.2  # of a channel that drains 1 km2
    sinuosity: float = 1.0
    braiding: float = 0.2
    perennial_km2: float = 0.0  # catchment below which the bed is dry
    turbidity: float = 0.12


# fmt: off
CLIMATES: dict[str, Climate] = {c.name: c for c in (
    Climate("montane", 74, 0.3, 62, 0.72, (45, 160), 70, ((6, 0.12), (20, 0.3)), grain=0.5, moraines=3, channel_km2=0.2, width=3.0,
                       sinuosity=0.7, braiding=0.45, turbidity=0.06),
    Climate("temperate", 12, 0.45, 80, 0.55, (30, 140), 9, ((3.5, 0.15), (10, 0.45)), width=3.4, sinuosity=1.25, braiding=0.12, turbidity=0.2),
    Climate("arid", 46, 0.3, 40, 0.68, (0, 0), 7, ((3, 0.25),), grain=0.35, fault=0.52, strata=34, channel_km2=0.12, width=3.6,
                    sinuosity=0.55, braiding=1.0, perennial_km2=400, turbidity=0.5),
    Climate("mediterranean", 26, 0.4, 55, 0.62, (8, 50), 7, ((3, 0.2),), grain=0.3, sea=0.44, channel_km2=0.15, width=2.6, sinuosity=0.8,
                             braiding=0.5, perennial_km2=2.5, turbidity=0.14),
    Climate("boreal", 3.4, 0.35, 95, 0.5, (40, 200), 5, ((2.2, 0.3),), ice=5.0, channel_km2=0.35, width=3.2, sinuosity=1.35, braiding=0.25,
                      turbidity=0.32),
    Climate("coastal", 17, 0.4, 62, 0.6, (50, 220), 8, ((3, 0.25),), sea=0.43, drowned=26, dunes=4.0, width=3.4, sinuosity=1.1, braiding=0.15,
                       turbidity=0.24),
    Climate("river_valley", 9, 0.35, 95, 0.5, (260, 900), 13, ((3, 0.1), (8, 0.25), (16, 0.5)), width=3.0, sinuosity=1.5, braiding=0.25,
                            turbidity=0.3),
    Climate("agricultural_plain", 2.6, 0.45, 130, 0.45, (60, 260), 5, ((2, 0.2),), channel_km2=0.35, width=3.0, sinuosity=1.5, braiding=0.08,
                                  turbidity=0.4),
)}
# fmt: on


@dataclass
class Landscape:
    """A solved region. ``z`` is the ground, bed of lakes and sea included, and every dry cell of it drains."""

    z: np.ndarray
    cell: float
    climate: Climate
    drainage: Drainage
    area: np.ndarray  # square metres that drain through each cell, those beyond the region included
    outlets: np.ndarray
    base: np.ndarray  # a smooth surface through the valley floors
    lakes: np.ndarray  # surface of still water inland, NaN elsewhere
    rock: np.ndarray  # how easily the ground wears, about 0.4 to 2.5
    sea_level: float | None = None
    entry: tuple[int, int] | None = None  # where the river comes in

    @property
    def water(self) -> np.ndarray:
        """Cells under a lake or the sea."""
        out = np.isfinite(self.lakes)
        return out if self.sea_level is None else out | (self.z < self.sea_level)


# Solving -----------------------------------------------------------------------


def _regrid(z: np.ndarray, n: int, rng, bend: float) -> np.ndarray:
    """A finer copy, bent by ``bend`` samples so that valleys drawn in eight directions lose their straight runs."""
    at = np.linspace(0, z.shape[0] - 1, n)
    hold = np.minimum(at, at[::-1])
    hold = smoothstep(0, 8, np.minimum(*np.meshgrid(hold, hold)))
    knots = cubic(z, at, at)
    ratio = (n - 1) / (z.shape[0] - 1)
    shift = [bend * ratio * hold * noise(rng, at, at, 11.0, 2, 0.4) for _ in range(2)]
    where = [axis + move for axis, move in zip(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), shift)]
    return ndimage.map_coordinates(knots, where, order=1, mode="nearest")


def _perimeter(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns once around the border."""
    k = np.arange(n - 1)
    zero, top = np.zeros(n - 1, int), np.full(n - 1, n - 1)
    return np.concatenate([zero, k, top, top - k]), np.concatenate([k, top, top - k, zero])


class _Frame(NamedTuple):
    cell: float
    X: np.ndarray
    Y: np.ndarray
    u: np.ndarray  # the way the land falls, about -1.4 to 1.4
    rise: np.ndarray
    rock: np.ndarray  # how easily it wears
    outlets: np.ndarray
    supply: np.ndarray  # square metres of catchment that each cell brings
    entry: tuple[int, int] | None
    front: np.ndarray | None  # metres past the foot of the range
    shore: np.ndarray | None  # metres out to sea


class _Setting:
    """The things about a region that no process decides: where it opens, where it rises and what it is made of."""

    def __init__(self, climate: Climate, seed: int, extent: float):
        self.climate, self.extent = climate, extent
        self.rng = rng_for(seed, "land", climate.name)
        rng = self.rng
        self.trend = rng.uniform(0, 2 * math.pi)  # the way the land falls
        self.strike = self.trend + math.pi / 2 + rng.normal(0, 0.35)  # the way its ranges run
        lo, hi = climate.inflow_km2
        self.inflow = 1e6 * math.exp(rng.uniform(math.log(lo), math.log(hi))) if lo else 0.0
        self.rise_seed, self.rock_seed, self.open_seed = (int(v) for v in rng.integers(1, 2**31, 3))
        self.bow = rng.uniform(-0.22, 0.22)
        self.front = climate.fault + rng.uniform(-0.1, 0.1)
        self.entry_turn = rng.normal(0, 0.5)

    def frame(self, n: int) -> _Frame:
        """The setting on a grid of ``n`` samples a side. Noise is drawn afresh from one seed, so all grids agree."""
        c, half = self.climate, self.extent / 2
        x = np.linspace(-half, half, n)
        X, Y = np.meshgrid(x, -x)
        u, v = rotate(X / half, Y / half, -self.trend)
        draw = rng_for(self.rise_seed, "rise")
        broad = noise(draw, x, -x, 0.42 * self.extent, 3, 0.55)

        def ranges(X, Y):  # folded across the strike, stretched along it
            along, across = rotate(X, Y, -self.strike)
            return fractal_noise(draw, 0.33 * along, across, 0.2 * self.extent, 3, 0.5)

        fold = _coarsely(ranges, x, -x, 0.05 * self.extent)
        wave = [noise(draw, x, -x, w * self.extent, 4, 0.5) for w in (0.3, 0.16)]
        front = shore = None
        lift = smoothstep(-1.1, 1.2, lerp(broad, fold, c.grain) - 0.35 * u)
        if c.fault:
            front = half * (u + 1.4 * self.bow * v + 0.07 * wave[0] - (1 - 2 * self.front))
            lift = np.where(front > 0, 0.0, lift) * smoothstep(60, -260, front)
        rise = c.steepness * (c.lowland + (1 - c.lowland) * lift)
        if c.fault:
            rise *= lerp(0.02, 1, smoothstep(40, -60, front))
        rock = np.exp(0.42 * wave[1])
        # The border drains where noise and the regional fall leave it low, and is a divide elsewhere.
        r, q = _perimeter(n)
        around = np.linspace(0, 2 * math.pi, len(r), endpoint=False)
        ring = rng_for(self.open_seed, "open")
        swell = sum(ring.normal() * np.cos(k * around) + ring.normal() * np.sin(k * around) for k in range(1, 7)) / 3
        score = 1.1 * u[r, q] + 0.45 * swell
        gate = score > np.quantile(score, 0.72)
        outlets = np.zeros((n, n), bool)
        if c.sea:
            shore = half * (u + 1.6 * self.bow * v**2 + 0.1 * wave[0])
            shore -= np.quantile(shore[:: max(1, n // 97), :: max(1, n // 97)], 1 - c.sea)
            outlets = shore > 0
            gate = outlets[r, q]
        outlets[r[gate], q[gate]] = True
        entry = None
        if self.inflow:
            heading = np.arctan2(v[r, q], -u[r, q]) - self.entry_turn
            k = int(np.argmin(np.where(gate, 9, np.abs(np.angle(np.exp(1j * heading))))))
            entry = (int(r[k]), int(q[k]))
        cell = self.extent / (n - 1)
        supply = np.full((n, n), cell * cell)
        if entry:
            supply[entry] += self.inflow
        return _Frame(cell, X, Y, u, rise, rock, outlets, supply, entry, front, shore)


def evolve(setting: _Setting, grids=((97, 34, 1.5), (193, 14, 0.8), (385, 6, 0.5), (705, 2, 0.3))) -> np.ndarray:
    """Uplift against rivers and creep, refined from a coarse grid to a fine one. Each grid is (samples, steps, step length)."""
    c, z = setting.climate, None
    for n, steps, dt in grids:
        f = setting.frame(n)
        cell, outlets = f.cell, f.outlets
        rng = rng_for(setting.rise_seed, "solve", n)
        rough = 0.04 * c.steepness ** 0.7 * noise(rng, f.X[0], f.Y[:, 0], 9 * cell, 3, 0.7)
        if z is None:
            z = 0.7 * c.steepness * (1 - f.u) + 0.5 * c.steepness * noise(rng, f.X[0], f.Y[:, 0], 0.3 * setting.extent) + 5 * rough
        else:
            z = _regrid(z, n, rng, 1.3) + rough
        z[outlets] = 0
        bias = direction_bias(rng, z.shape)
        spread = math.sqrt(2 * dt * c.creep ** (1 + 2 * M)) / cell
        for step in range(steps):
            z = z + f.rise * dt
            z[outlets] = 0
            z = blur(z, min(spread, 2.5))
            z[outlets] = 0
            flow = Drainage(z, cell, outlets, bias)
            area = flow.accumulate(f.supply)
            if step == steps - 1:
                z = flow.fill(z)
            z = flow.relax(z, dt * f.rock * _incision(area, 0.75 * c.creep) / np.maximum(flow.run, cell).reshape(z.shape))
            z = flow.rest(z, c.repose * np.clip(f.rock, 0.75, 1.15))
    return z


# Landforms ---------------------------------------------------------------------


def valley_floor(z: np.ndarray, area: np.ndarray, cell: float, least: float, outlets: np.ndarray) -> np.ndarray:
    """A smooth surface through the channels and the outlets. Near a river it is the river's height, far from any it is broader."""
    channel = area > least
    weight = np.where(channel, (area / least) ** 0.75, np.where(outlets, 1.0, 0.0))
    total, heights = np.zeros(z.shape), np.zeros(z.shape)
    for reach, share in ((90, 1.0), (260, 2e-2), (800, 2e-4), (2600, 1e-6)):
        total += share * reach**2 * np.maximum(blur(weight, reach / cell, 5.0), 0)
        heights += share * reach**2 * blur(weight * (z - z.min()), reach / cell, 5.0)
    return z.min() + heights / np.maximum(total, 1e-12)


def _above(x, soft):
    """max(0, x), rounded over ``soft`` metres."""
    return 0.5 * (x + np.sqrt(x * x + soft * soft))


def _steps(height, treads, wander):
    """Flatten the ground at each tread height. Slopes between treads steepen to make up for it."""
    out = height
    for level, keep in treads:
        level = level * (1 + 0.3 * wander)
        half = 0.34 * level
        t = (out - level) / half
        # Runs level through the tread and meets the old ground, slope and all, at both ends.
        flat = level + half * t * (keep + (1 - keep) * np.abs(t) * (2 - np.abs(t)))
        out = np.where(np.abs(t) < 1, flat, out)
    return out


def _bajada(z, front, extent, rng):
    """Lift a range above its basin and lay the long concave slope of its waste between the two."""
    height = rng.uniform(75, 130)
    return z + height * np.exp(-np.maximum(front, 0) / (0.13 * extent))


def _fans(z, area, X, Y, front, cell, rng):
    """Alluvial cones that spread from the mouth of every canyon and merge into one apron."""
    spots = np.flatnonzero((np.abs(front + 30) < 1.5 * cell) & (area > 0.1e6))
    spots = spots[np.argsort(-area.ravel()[spots], kind="stable")]
    apexes = []
    for k in spots:
        x, y, reach = X.flat[k], Y.flat[k], 1.5 * math.sqrt(area.flat[k])
        if all(math.hypot(x - ax, y - ay) > 0.4 * max(reach, r) for ax, ay, r, _ in apexes):
            apexes.append((x, y, reach, z.flat[k]))
        if len(apexes) == 26:
            break
    if not apexes:
        return z
    soft, total = 4.0, 0.0
    for x, y, reach, top in apexes:
        grade = float(np.clip(0.11 * (reach / 500) ** -0.35, 0.05, 0.16))
        # Steeper near the apex, as coarse load drops first.
        cone = top + 0.012 * reach - grade * 2.2 * reach * np.log1p(np.hypot(X - x, Y - y) / (2.2 * reach))
        total = total + np.exp(np.clip((cone - z) / soft, -60, 60))
    lobes = 0.7 * noise(rng, X[0], Y[:, 0], 210, 4, 0.55)
    return z + (_above(soft * np.log(total) + lobes, 5.0)) * smoothstep(-160, 40, front)


def _ridge(level, cell, width):
    """A ridge along the line where ``level`` is zero, equally wide wherever that runs."""
    south, east = np.gradient(level, cell)
    return np.exp(-((level / np.hypot(south, east).clip(0.5) / width) ** 2))


def _moraines(z, base, X, Y, climate, trend, rng):
    """Arcs of till across the valley floor, each left by a pause of the retreating ice."""
    half = X.max()
    u, v = rotate(X, Y, -trend)
    for k in range(climate.moraines):
        at = half * rng.uniform(-0.5, 0.55)
        wander = 110 * noise(rng, X[0], Y[:, 0], 620, 3)
        # Uphill of the arc lay the ice, whose snout bulges down the valley.
        away = u - at + (v - rng.uniform(-0.3, 0.3) * half) ** 2 / 2600 + wander
        height = rng.uniform(6, 13) * np.clip(0.9 + 0.5 * noise(rng, X[0], Y[:, 0], 210, 3), 0, None)
        z = z + height * _ridge(away, X[0, 1] - X[0, 0], 42) * smoothstep(38, 6, z - base)
    return z


def _streamlined(z, base, X, Y, climate, rng):
    """Drumlins, an esker and kettles from ice that moved one way over the whole region."""
    heading, reach = rng.uniform(0, math.pi), X.max()
    x, y = X[0], Y[:, 0]
    offset = rng.uniform(-0.4, 0.4) * reach

    def drumlins(X, Y):
        along, across = rotate(X, Y, -heading)
        return fractal_noise(rng, 0.27 * along, across, 290, 2, 0.4)

    def esker(X, Y):
        along, across = rotate(X, Y, -heading)
        return across - offset - 0.24 * reach * fractal_noise(rng, along, np.zeros_like(along), 2300, 3, 0.5)

    z = z + climate.ice * _coarsely(drumlins, x, y, 145) * smoothstep(-0.5, 5, z - base)
    # Meltwater laid it down in a tunnel that wound through the low ground.
    winding = _coarsely(esker, x, y, 575) + 85 * noise(rng, x, y, 520, 3, 0.45)
    crest = np.clip(0.6 + 0.8 * noise(rng, x, y, 420, 3), 0, 1.6)
    z = z + 1.1 * climate.ice * _ridge(winding, x[1] - x[0], 26) * crest * smoothstep(30, 8, z - base)
    hollow = smoothstep(1.15, 2.3, noise(rng, x, y, 420, 3, 0.42) + 0.35 * noise(rng, x, y, 2600, 2))
    return z - 2.0 * climate.ice * hollow * smoothstep(14, 2, z - base), hollow


def _strata(z, X, Y, climate, front, rng):
    """Hard beds that hold cliffs and the benches of softer rock between them."""
    thick = climate.strata
    dip = rng.uniform(0.004, 0.02)
    way = rng.uniform(0, 2 * math.pi)
    bed = z + dip * (X * math.cos(way) + Y * math.sin(way)) + 4.0 * noise(rng, X[0], Y[:, 0], 900, 3)
    phase = bed / (2 * thick)
    part = phase - np.floor(phase)
    # Two thirds of each cycle is a gentle slope, and the hard third a cliff.
    stepped = np.where(part < 0.66, 0.4 * part / 0.66, 0.4 + 0.6 * smoothstep(0.66, 1.0, part))
    amount = 0.75 if front is None else 0.75 * smoothstep(-80, -500, front)
    return z + amount * 2 * thick * (stepped - part)


def _coast(z, c, X, Y, shore, cell, rng):
    """Height above a sea that has cut terraces or built a barrier beach."""
    x, y = X[0], Y[:, 0]
    out = np.maximum(shore, 0)
    height = z - c.drowned - 0.004 * out
    if c.drowned:
        # Waves close the shore between headlands with a bar, except where the drowned valley runs deep.
        land = blur((height > 0).astype(float), 330 / cell)
        south, east = np.gradient(land, cell)
        steep = np.hypot(south, east)
        off = (land - 0.42) / np.maximum(steep, 3e-4)
        open_sea = smoothstep(4e-4, 9e-4, steep) * smoothstep(-17, -9, blur(height, 60 / cell))
        crest = 2.4 + c.dunes * np.clip(0.45 + 0.5 * noise(rng, x, y, 95, 3, 0.55), 0, 1.4)
        bar = -7 + (7 + crest) * np.exp(-((off / 75) ** 2)) * open_sea
        height = np.where(np.abs(off) < 220, np.maximum(height, bar), height)
        depth = 15.0
    else:
        # Old shorelines, lifted out of the sea one after another.
        height = _steps(height, ((8, 0.1), (24, 0.1), (50, 0.14)), 0.8 * noise(rng, x, y, 1500, 3))
        # The strand crosses the water line at an even grade, whatever the grid made of it.
        strand = shore + 9 * noise(rng, x, y, 130, 3, 0.55)
        height = np.where(strand > 0, -0.05 * strand, height)
        height = lerp(height, -0.05 * strand, smoothstep(-55, -8, strand))
        depth = 34.0
    height = lerp(height, blur(height, 45 / cell), smoothstep(-2.5, -8, height))
    # The floor shelves gently, whatever the drowned hills did.
    return np.where(height < 0, -depth * (1 - np.exp(height / (0.8 * depth))), height)


def _still_water(z, area, cell, outlets, climate, hollow):
    """Hollows deep and wide enough to hold a lake, with the height of their surface."""
    lakes = np.full(z.shape, np.nan)
    if hollow is None:
        return lakes
    brim = Drainage(z, cell, outlets).fill(z, 0.0)
    deep = brim - z > 0.35
    label, count = ndimage.label(deep)
    if not count:
        return lakes
    which = np.arange(1, count + 1)
    size = ndimage.sum_labels(np.ones(z.shape), label, which) * cell**2
    depth = ndimage.maximum(brim - z, label, which)
    keep = (ndimage.maximum(hollow, label, which) > 0.05) & (size > 1800) & (depth > 0.9) & (size < 6e5)
    # A lake stands a little below its lowest rim, where its outflow has cut down.
    level = ndimage.minimum(brim, label, which) - 0.12
    held = np.concatenate([[False], keep])[label]
    lakes[held] = np.concatenate([[0], level])[label][held]
    lakes[z >= lakes] = np.nan
    return lakes


def shape(setting: _Setting, z: np.ndarray, samples: int) -> Landscape:
    """Carry an eroded relief to the final grid and lay the deposits and marks of its climate on it."""
    c = setting.climate
    f = setting.frame(samples)
    cell, X, Y, rock, outlets, supply = f.cell, f.X, f.Y, f.rock, f.outlets, f.supply
    rng = rng_for(setting.rock_seed, "forms")
    z = _regrid(z, samples, rng, 0.35)
    bias = direction_bias(rng, z.shape)
    if c.fault:
        z = _bajada(z, f.front, setting.extent, rng)
    if c.strata:
        z = _strata(z, X, Y, c, f.front, rng)
    flow = Drainage(z, cell, outlets, bias)
    area = flow.accumulate(supply)
    if c.fault:
        z = _fans(z, area, X, Y, f.front, cell, rng)
        flow = Drainage(z, cell, outlets, bias)
        canyons = np.where(f.front < 60, 60.0, 1.5)
        z = flow.breach(z, canyons)
        area = flow.accumulate(supply)
    least = 1e6 * c.channel_km2
    base = valley_floor(z, area, cell, 2 * least, outlets)
    # Rivers fill their valleys with what they carry. The fill meets the walls at a contour, so its edge is dendritic.
    grown = np.where(area > 2 * least, (area / 1e8) ** 0.4, 0)
    thick = np.where(area > 2 * least, area**0.75, 0)
    mean = np.where(outlets, 0.0, 1.0) * np.maximum(blur(thick * grown, 170 / cell, 5.0), 0) / (np.maximum(blur(thick, 170 / cell, 5.0), 0) + 0.01 * least**0.75)
    fill = base + c.alluvium * mean - 0.6
    z = fill + _above(z - fill, 0.35 * c.alluvium * mean + 0.2)
    wander = noise(rng, X[0], Y[:, 0], 1300, 3)
    z = fill + _steps(z - fill, c.terraces, wander) if c.terraces else z
    if c.moraines:
        z = _moraines(z, fill, X, Y, c, setting.trend, rng)
        z = Drainage(z, cell, outlets, bias).breach(z, 28.0)  # the river keeps its way through the till
    hollow = None
    if c.ice:
        z, hollow = _streamlined(z, fill, X, Y, c, rng)
    sea = None
    if c.sea:
        z = _coast(z, c, X, Y, f.shore, cell, rng)
        fill, sea = fill - c.drowned, 0.0
    # One more pass of runoff and rockfall ties the new forms into the drainage.
    under = outlets if sea is None else outlets | (z < sea)
    z = z + 0.05 * c.steepness**0.4 * noise(rng, X[0], Y[:, 0], 5 * cell, 2)
    lakes = _still_water(z, area, cell, under, c, hollow)
    ends = under | np.isfinite(lakes)
    level = np.where(np.isfinite(lakes), lakes, z)
    if sea is not None:
        level = np.maximum(level, sea)
    flow = Drainage(level, cell, ends, bias)
    area = flow.accumulate(supply)
    worked = flow.relax(flow.fill(level), 0.12 * rock * _incision(area, 1.2 * c.creep) / cell)
    worked = blur(flow.rest(worked, c.repose * np.clip(rock, 0.8, 1.15)), 0.75)
    worked = np.where(ends, level, worked)
    dry = ~ends
    # Lakes spill over their rims, so the ground between them has to lead on to the next outlet.
    flow = Drainage(worked, cell, under, bias)
    conditioned = flow.fill(worked)
    area = flow.accumulate(supply)
    z = np.where(dry, conditioned, z)
    # The way out of a lake sets its level.
    label, count = ndimage.label(np.isfinite(lakes), np.ones((3, 3)))
    if count:
        lakes = np.where(label > 0, np.concatenate([[np.nan], ndimage.minimum(conditioned, label, np.arange(1, count + 1))])[label], np.nan)
        z = np.where(label > 0, np.minimum(z, lakes - 0.05), z)
    return Landscape(z, cell, c, flow, area, under, fill, lakes, rock, sea, f.entry)


def landscape(climate: Climate, seed: int, extent: float, samples: int = 897) -> Landscape:
    """The land of a climate over a square ``extent`` metres a side."""
    setting = _Setting(climate, seed, extent)
    return shape(setting, evolve(setting), samples)


# Finer grids -------------------------------------------------------------------


def refine(
    z: np.ndarray, cell: float, fixed: np.ndarray, rng, *, rough: float, wavelength: float, strength: float, head: float, repose: float = 0.7,
    steps: int = 3, keep: float = 28.0, creep: float = 1.2, fade: np.ndarray | float = 1.0,
) -> np.ndarray:  # fmt: skip
    """Cut hollows and gullies into ground that a coarser grid left smooth.

    ``fixed`` cells keep their height and take the water: streams, shores and the border. ``rough`` is the noise
    that seeds the gullies, relative to the slope, and ``head`` the length of slope that starts one. Only change finer than ``keep`` metres is kept, so hills stay put.
    """
    south, east = np.gradient(blur(z, 4 / cell), cell)
    slope = np.hypot(south, east)
    octaves = max(1, round(math.log2(max(2.0, wavelength / (3 * cell)))))
    seedling = noise(rng, np.arange(z.shape[1]) * cell, np.arange(z.shape[0]) * cell, wavelength, octaves, 0.55)
    cut = z + rough * wavelength * np.clip(slope, 0, 0.6) * seedling * fade
    bias = direction_bias(rng, z.shape)
    for _ in range(steps):
        cut = np.where(fixed, z, cut)
        flow = Drainage(cut, cell, fixed, bias)
        area = flow.accumulate(cell * cell)
        cut = flow.relax(flow.fill(cut), strength * _incision(area, head) / cell)
        cut = blur(flow.rest(cut, repose), creep / cell)
    change = np.where(fixed, 0, cut - z)
    change -= blur(change, keep / cell)
    out = np.where(fixed, z, z + change * fade)
    return Drainage(out, cell, fixed, bias).fill(out)


__all__ = ["CLIMATES", "Climate", "Drainage", "Landscape", "at_once", "blur", "cubic", "direction_bias", "edge", "landscape", "noise", "pits", "refine"]
