"""Rivers, from the drainage of a region to the bed and the water of a tile.

``trace`` turns channel cells into streams that run from source to mouth, lets the larger ones migrate across
their valley floors, and gives every reach its width, bends and water level. ``carve`` cuts those streams into any
grid of the same land, coarse or fine, so that all grids agree on where the water is.

A cross section is set by the bend it lies in. The current presses on the outer bank, which stands steep over a
scour pool, and drops its load on the inner one, which shelves up from the water as a point bar. Between bends the
channel is shallow, fast and narrow. Water level drops mostly over those riffles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.signal import lfilter
from scipy.spatial import cKDTree

from .contract import HydroBody, HydroContract
from .erosion import Landscape, at_once, blur, noise
from .geometry import fractal_noise, lerp, rng_for, smoothstep

G = 9.81
RIVER_M = 12.0  # a stream this wide is a river
STREAM, RIVER, POND, SEA = 1, 2, 3, 4  # codes in HydroContract.body
GULLY = 150.0  # metres of course below which a tributary only runs after rain
BROOK = 1.6  # least width in metres of water that runs all year. Anything thinner breaks up into puddles on the DEM
FRAY = 0.2  # how far the banks stray from their mean line, in shares of half the width
FOAM_MAX = 0.55  # share of the surface that the whitest streak covers
FIRST_ID = 900_001  # instance IDs of the bodies, far above those that a site hands out


@dataclass
class Stream:
    """A watercourse from source to mouth, with one value per node in every array."""

    xy: np.ndarray
    area: np.ndarray  # square metres
    width: np.ndarray  # from bank to bank
    level: np.ndarray  # of the water. A dry wash would stand this deep in a flood
    bank: np.ndarray  # height of the floodplain above the water
    bend: np.ndarray  # -1 to 1, positive where the channel turns left and its inner bank is on the left
    order: int = 1  # after Strahler, at the mouth
    wet: bool = True
    still: bool = False  # a pond in an abandoned bend
    joins: bool = False  # ends in a larger stream

    @property
    def pool(self) -> np.ndarray:
        """Depth of the scour at a full bend."""
        return np.clip(0.28 + 0.27 * np.sqrt(self.width), 0.45, 3.6)

    @property
    def riffle(self) -> np.ndarray:
        """Depth over a crossing."""
        return np.clip(0.07 + 0.045 * np.sqrt(self.width), 0.1, 0.6)


# Tracing ------------------------------------------------------------------------


def _stems(land: Landscape, least: float):
    """Channel cells as paths from source to mouth, largest catchment first, with the order at each mouth."""
    area, to = land.area.ravel(), land.drainage.receiver
    ends = land.outlets.ravel()
    cells = np.flatnonzero((area >= least) & ~ends)
    cells = cells[np.argsort(area[cells], kind="stable")]
    # The main donor of a cell is the channel cell with the largest catchment that drains into it.
    donor = np.full(area.size, -1)
    donor[to[cells]] = cells
    order, twice = np.zeros(area.size, np.int8), np.zeros(area.size, bool)
    for c in cells.tolist():  # upstream first, as catchments only grow
        o = order[c] = max(1, order[c] + twice[c])
        t = to[c]
        if o > order[t]:
            order[t], twice[t] = o, False
        elif o == order[t]:
            twice[t] = True
    mouths = cells[(donor[to[cells]] != cells) | ends[to[cells]]]
    stems = []
    for mouth in mouths[::-1].tolist():
        path = [int(to[mouth]), mouth]
        while (c := donor[path[-1]]) >= 0:
            path.append(int(c))
        stems.append((np.array(path[::-1]), int(order[mouth]), not ends[to[mouth]]))
    return stems


class _Paths:
    """Many streams in flat arrays: positions and values per node, and the stream each node is part of."""

    def __init__(self, lines: list[np.ndarray], values: list[np.ndarray]):
        self.xy = np.concatenate(lines)
        self.values = np.concatenate(values)  # logarithm of the width
        self.stem = np.repeat(np.arange(len(lines)), [len(line) for line in lines])

    @property
    def width(self):
        return np.exp(self.values)

    def ends(self) -> np.ndarray:
        """Distance in nodes to the nearer end of the stream."""
        count = np.bincount(self.stem)
        first = np.concatenate([[0], np.cumsum(count)[:-1]])
        k = np.arange(len(self.stem)) - first[self.stem]
        return np.minimum(k, count[self.stem] - 1 - k)

    def respace(self, spacing):
        """Put the nodes ``spacing(width)`` apart."""
        run = np.hypot(*np.diff(self.xy, axis=0).T)
        w = self.width
        step = np.maximum(run / spacing(0.5 * (w[1:] + w[:-1])), 1e-6)
        same = self.stem[1:] == self.stem[:-1]
        at = np.concatenate([[0], np.cumsum(np.where(same, step, 1.0))])
        count = np.bincount(self.stem)
        last = np.cumsum(count) - 1
        first = last - count + 1
        length = at[last] - at[first]
        parts = np.maximum(np.ceil(length).astype(int), 3)
        stem = np.repeat(np.arange(len(count)), parts + 1)
        begin = np.concatenate([[0], np.cumsum(parts + 1)[:-1]])
        k = np.arange(len(stem)) - begin[stem]
        new = np.minimum(at[first][stem] + k * (length / parts)[stem], at[last][stem])
        self.xy = np.column_stack([np.interp(new, at, self.xy[:, i]) for i in (0, 1)])
        self.values, self.stem = np.interp(new, at, self.values), stem

    def smooth(self, rounds: int):
        """Round the lines while their ends stay put. ``rounds`` spread by the square root of half their number of nodes."""
        share = 0.25 * (self.stem[2:] == self.stem[:-2])[:, None]
        for _ in range(rounds):
            step = np.diff(self.xy, axis=0)
            self.xy[1:-1] += share * (step[1:] - step[:-1])

    def split(self, *values) -> list[list[np.ndarray]]:
        cuts = np.cumsum(np.bincount(self.stem))[:-1]
        return [np.split(v, cuts) for v in values]

    def frame(self):
        """Unit tangents and curvature, positive to the left."""
        d = np.gradient(self.xy, axis=0)
        run = np.maximum(np.hypot(*d.T), 1e-9)
        t = d / run[:, None]
        dt = np.gradient(t, axis=0) / run[:, None]
        return t, np.where(self.ends() > 1, t[:, 0] * dt[:, 1] - t[:, 1] * dt[:, 0], 0.0), run


def _lagged(values: np.ndarray, nodes: float) -> np.ndarray:
    """The mean over what lies upstream, fading over ``nodes``."""
    keep = math.exp(-1 / nodes)
    return lfilter([1 - keep], [1, -keep], values)


def _migrate(paths: _Paths, height, sinuosity: float, rng, steps: int = 125) -> list[tuple[np.ndarray, float]]:
    """Let bends grow, move downstream and cut themselves off, after Howard and Knutson (1984).

    A bank wears in proportion to the curvature upstream of it, less that beside it. ``height`` gives the rise of
    the ground above the valley floor, which stops a river where it meets a valley wall. Returns the loops left behind.
    """
    loops = []
    spacing = lambda w: np.maximum(2.0, 0.5 * w)
    paths.respace(spacing)
    # Something has to start the bends.
    paths.xy += (0.35 * paths.width * smoothstep(2, 14, paths.ends()))[:, None] * np.column_stack([_wander(rng, len(paths.stem), 3.5) for _ in range(2)])
    paths.smooth(2)
    for step in range(steps):
        t, curve, _ = paths.frame()
        w = paths.width
        turn = np.clip(curve * w, -0.7, 0.7)
        press = -turn + 2.5 * _lagged(turn, 5)
        outward = np.column_stack([t[:, 1], -t[:, 0]])  # right of the flow, the outer side of a left turn
        move = 0.25 * sinuosity * w * np.clip(press, -0.6, 0.6)
        ahead = paths.xy + outward * (np.sign(move) * 1.3 * w)[:, None]
        firm = np.exp(-np.maximum(height(ahead) - 0.8, 0) / 0.5)
        move *= firm * smoothstep(2, 14, paths.ends())
        paths.xy = paths.xy + outward * move[:, None]
        paths.smooth(1)
        if step % 10 == 9:
            loops += _cut_off(paths)
        if step % 3 == 2:
            paths.respace(spacing)
    return loops


def _cut_off(paths: _Paths) -> list[tuple[np.ndarray, float]]:
    """Join a river across every neck narrower than its channel, and hand back the loops."""
    w = paths.width
    d, near = cKDTree(paths.xy).query(paths.xy, k=9, workers=4)  # neighbours along the stream fill most of these
    a = np.repeat(np.arange(len(w)), 8)
    b, d = near[:, 1:].ravel(), d[:, 1:].ravel()
    neck = (b - a > 8) & (d < 1.35 * w[a])
    neck[neck] = paths.stem[a[neck]] == paths.stem[b[neck]]
    a, b = a[neck], b[neck]
    keep, loops, done = np.ones(len(w), bool), [], -1
    for k in np.lexsort((-b, a)):
        i, j = int(a[k]), int(b[k])
        if i > done:
            done = j
            keep[i + 1 : j] = False
            if j - i > 16:
                loops.append((paths.xy[i + 1 : j].copy(), float(w[i])))
    paths.xy, paths.values, paths.stem = paths.xy[keep], paths.values[keep], paths.stem[keep]
    return loops


def _on_grid(land: Landscape, values: np.ndarray):
    """A function that reads a raster of the region at points."""
    half = land.cell * (land.z.shape[0] - 1) / 2

    def at(xy):
        return ndimage.map_coordinates(values, [(half - xy[:, 1]) / land.cell, (xy[:, 0] + half) / land.cell], order=1, mode="nearest")

    return at


def _lead(line: np.ndarray, log: np.ndarray, goal: np.ndarray, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut a stream short at a node and lead it on to a point."""
    gap = float(np.hypot(*(goal - line[stop])))
    tail = np.linspace(line[stop], goal, max(2, math.ceil(gap / max(2.0, 0.5 * math.exp(log[stop])))) + 1)[1:]
    return np.concatenate([line[: stop + 1], tail]), np.concatenate([log[: stop + 1], np.full(len(tail), log[stop])])


def _confluences(lines, logs, hosts, broad):
    """End every tributary at the bank it first meets, or lead it to where its larger stream runs now."""
    tree = reach = None
    trees = {}
    order = broad + [k for k in range(len(lines)) if k not in set(broad)]
    for n, k in enumerate(order):
        if hosts[k] is not None:
            line, log = lines[k], logs[k]
            stop, goal = len(line) - 1, None
            if tree is not None:
                d, node = tree.query(line)
                met = np.flatnonzero(d[1:] < 0.5 * reach[node[1:]]) + 1
                if len(met):
                    stop, goal = int(met[0]), tree.data[node[met[0]]]
            if goal is None:
                host = hosts[k]
                if host not in trees:
                    trees[host] = cKDTree(lines[host])
                d, node = trees[host].query(line[-1])
                goal = trees[host].data[node]
                if tree is not None and (other := tree.query(line[-1]))[0] < d:
                    goal = tree.data[other[1]]
            lines[k], logs[k] = _lead(line, log, goal, stop)
        if k in broad:
            done = order[: n + 1]
            tree, reach = cKDTree(np.concatenate([lines[i] for i in done])), np.exp(np.concatenate([logs[i] for i in done]))


def trace(land: Landscape, seed: int) -> list[Stream]:
    """The streams of a region, largest first, and the ponds they left behind."""
    c, rng = land.climate, rng_for(seed, "streams", land.climate.name)
    stems = _stems(land, 1e6 * c.channel_km2)
    if not stems:
        return []
    n = land.z.shape[1]
    half = land.cell * (n - 1) / 2
    lines, logs = [], []
    owner = {}
    for k, (path, _, _) in enumerate(stems):
        owner |= dict.fromkeys(path[:-1].tolist(), k)
        lines.append(np.column_stack([path % n * land.cell - half, half - path // n * land.cell]))
        area = np.maximum.accumulate(np.append(land.area.ravel()[path[:-1]], 0))
        logs.append(np.log(c.width * (area / 1e6) ** 0.4))
    hosts = [owner.get(int(path[-1])) if joins else None for path, _, joins in stems]
    # Grid paths turn by 45 degrees at a time. Rounded off, they wander as the ground around them does.
    paths = _Paths(lines, logs)
    paths.smooth(9)
    paths.xy += 5.5 * min(1.3, c.sinuosity) * np.column_stack([fractal_noise(rng, *paths.xy.T, 46.0, 2, 0.6) for _ in range(2)])
    (lines,) = paths.split(paths.xy)
    # Only the lower course of a large stream has the room and the power to migrate.
    broad, loops = {}, []
    for k, w in enumerate(logs):
        if (w > math.log(3.4)).sum() > 8:
            broad[k] = int(np.argmax(w > math.log(3.4)))
    if broad:
        moving = _Paths([lines[k][i:] for k, i in broad.items()], [logs[k][i:] for k, i in broad.items()])
        loops = _migrate(moving, _on_grid(land, land.z - land.base), c.sinuosity, rng)
        for (k, i), xy, w in zip(broad.items(), *moving.split(moving.xy, moving.values)):
            lines[k], logs[k] = np.concatenate([lines[k][:i], xy]), np.concatenate([logs[k][:i], w])
    # Brooks follow the ones that migrate: too weak to cut loops, they still swing across their own floor.
    paths = _Paths(lines, logs)
    paths.respace(lambda w: np.maximum(2.0, 0.5 * w))
    paths.smooth(3)
    _swing(paths, c.sinuosity, rng)
    lines, logs = paths.split(paths.xy, paths.values)
    _confluences(lines, logs, hosts, list(broad))
    paths = _Paths(lines, logs)
    paths.respace(lambda w: np.maximum(2.0, 0.5 * w))
    paths.smooth(3)
    return _regime(land, paths, stems, loops, rng)


def _swing(paths: _Paths, sinuosity: float, rng):
    """Bends some eleven widths long in the reaches too narrow for ``_migrate``. No two swing equally far."""
    t, _, run = paths.frame()
    w, count = paths.width, len(paths.stem)
    phase = np.cumsum(run / np.maximum(11 * w, 16)) * 2 * math.pi + 1.6 * _wander(rng, count, 9)
    reach = np.clip(1.25 + 0.6 * _wander(rng, count, 12), 0.25, 2.2) * min(1.3, sinuosity) * np.maximum(w, 1.4)
    reach *= smoothstep(4.6, 3.2, w) * smoothstep(1, 9, paths.ends())
    paths.xy += (reach * np.sin(phase))[:, None] * np.column_stack([-t[:, 1], t[:, 0]])


def _wander(rng, count: int, nodes: float) -> np.ndarray:
    """Unit noise along the streams with a scale of ``nodes``."""
    out = ndimage.gaussian_filter1d(rng.normal(size=count), nodes)
    return out * math.sqrt(2 * math.sqrt(math.pi) * nodes)


def _regime(land: Landscape, paths: _Paths, stems, loops, rng) -> list[Stream]:
    """Width, bends and levels of every stream."""
    c = land.climate
    _, curve, run = paths.frame()
    mean, count = paths.width, len(paths.stem)
    # Scour lags the bend that drives it. Where the course is straight, bars still alternate from side to side.
    curve = _lagged(ndimage.gaussian_filter1d(curve, 1.5), 1.6)
    force = np.tanh(4.5 * curve * mean)
    phase = np.cumsum(run / (6.2 * mean)) * 2 * math.pi + 1.4 * _wander(rng, count, 14) + rng.uniform(0, 7, len(stems))[paths.stem]
    bend = np.clip(force + 0.62 * (1 - np.abs(force)) * np.sin(phase), -1, 1)
    # Banks give way unevenly, and a riffle is narrower than a bend.
    swing = 0.32 * _wander(rng, count, 4.5) + 0.2 * _wander(rng, count, 15) + 0.42 * (np.abs(bend) - 0.55)
    width = mean * np.exp(np.clip(swing, -0.75, 0.85))
    ground = _on_grid(land, np.where(np.isfinite(land.lakes), land.lakes, land.z if land.sea_level is None else np.maximum(land.z, land.sea_level)))(paths.xy)
    # The settled stream that each tributary ends in lies nearest to its last node among those before it.
    last = np.cumsum(np.bincount(paths.stem)) - 1
    hosts = cKDTree(paths.xy).query(paths.xy[last], k=min(24, count))[1]
    levels = np.empty(count)
    streams = []
    split = paths.split(paths.xy, mean, width, bend, ground, run)
    for k, (xy, w0, w, e, z, ds) in enumerate(zip(*split)):
        bank = np.clip(0.26 + 0.2 * np.sqrt(w0), 0.4, 2.2) * (1 + 0.1 * np.abs(e))
        low = np.minimum.accumulate(z)
        level = ndimage.gaussian_filter1d(low, 6, mode="nearest") - bank
        level = np.minimum.accumulate(level)
        if land.sea_level is not None:
            level = np.maximum(level, land.sea_level)
        joins = stems[k][2]
        beyond = np.cumsum(ds[::-1])[::-1] - ds[-1]
        if joins:
            settled = hosts[k][paths.stem[hosts[k]] < k]
            end = levels[settled[0]] if len(settled) else level[-1]
            level = end + np.maximum(level - end, 0) * (1 - np.exp(-(beyond + 0.05) / (6 * w0 + 6)))
        level = level + 2e-5 * beyond
        # The water drops over riffles and lies nearly level in pools.
        drop = -np.diff(level, append=level[-1])
        ease = lerp(1.0, 0.12, smoothstep(0.15, 0.8, np.abs(e)))
        eased = drop * ease / np.maximum(ndimage.gaussian_filter1d(ease, 12, mode="nearest"), 0.05)
        total = drop.sum()
        if total > 0 and eased.sum() > 0:
            eased *= total / eased.sum()
            level = level[-1] + np.cumsum(eased[::-1])[::-1]
        levels[last[k] - len(xy) + 1 : last[k] + 1] = level
        area = 1e6 * (w0 / c.width) ** 2.5
        # What the last rain left in a short gully is no brook.
        length = float(np.hypot(*np.diff(xy, axis=0).T).sum())
        wet = bool(area[-1] >= 1e6 * c.perennial_km2) and not (joins and length < GULLY)
        if wet:  # a brook rises in a pool that fills a hollow, not at the end of a trench
            down = np.cumsum(ds) - ds[0]
            spring = 1 + 1.7 * np.exp(-(((down - 5) / 3.5) ** 2))
            w = np.maximum(w, BROOK) * np.where(down < 5, np.maximum(0.35, smoothstep(-2, 4, down)), 1) * spring
        streams.append(Stream(xy, area, w, level, bank, e, stems[k][1], wet, joins=joins))
    for line, w in loops:
        streams.append(_oxbow(land, line, w))
    return [s for s in streams if s is not None]


def _oxbow(land: Landscape, line: np.ndarray, width: float) -> Stream | None:
    """A crescent pond in a loop the river has left. Its ends have silted up."""
    k = len(line)
    s = np.linspace(0, 1, k)
    ground = _on_grid(land, land.z)(line)
    if np.ptp(ground) > 1.5 or (land.sea_level is not None and ground.min() < land.sea_level + 0.5):
        return None
    w = width * np.clip(1.15 * np.sin(math.pi * s) ** 0.55, 0.12, None)
    centre = line.mean(0)
    d = np.gradient(line, axis=0)
    side = np.sign(np.sum(d[:, 0] * (centre[1] - line[:, 1]) - d[:, 1] * (centre[0] - line[:, 0])))
    level = np.full(k, ground.min() - 0.5)
    return Stream(line, np.full(k, 1e4), w, level, np.maximum(ground - level, 0.3), np.full(k, 0.55 * side), wet=land.climate.perennial_km2 < 50, still=True)


# Cutting ------------------------------------------------------------------------

# From the inner bank at 0 to the outer bank at 1: height in shares of the bank, and depth in shares of the pool.
_X = np.linspace(0, 1, 257)
_BAR = PchipInterpolator([0, 0.1, 0.22, 0.32, 0.42, 0.9, 0.955, 1], [1, 0.5, 0.2, 0.05, 0, 0, 0.35, 1])(_X)
_SCOUR = PchipInterpolator([0, 0.28, 0.36, 0.46, 0.6, 0.76, 0.87, 0.93, 1], [0, 0, 0.06, 0.18, 0.6, 1, 0.92, 0.55, 0])(_X)
_LIP = PchipInterpolator([0, 0.09, 0.15, 0.85, 0.91, 1], [1, 0.3, 0, 0, 0.3, 1])(_X)
_SHEET = PchipInterpolator([0, 0.1, 0.24, 0.5, 0.76, 0.9, 1], [0, 0, 0.85, 1, 0.85, 0, 0])(_X)


def section(t, bend, bank, pool, riffle):
    """Height of the bed above the water at ``t`` from -1 on the right bank to 1 on the left one."""
    inner = 0.5 - 0.5 * np.where(np.asarray(bend) >= 0, t, -np.asarray(t))
    bowed = smoothstep(0.08, 0.78, np.abs(bend))
    curved = bank * np.interp(inner, _X, _BAR) - pool * np.interp(inner, _X, _SCOUR)
    straight = bank * np.interp(inner, _X, _LIP) - riffle * np.interp(inner, _X, _SHEET)
    return straight + (curved - straight) * bowed


@dataclass
class Water:
    """The streams, ponds and sea of one grid."""

    bed: np.ndarray
    surface: np.ndarray  # NaN where dry
    flow: np.ndarray
    foam: np.ndarray
    body: np.ndarray
    channel: np.ndarray  # inside the banks, dry bars included

    @property
    def wet(self) -> np.ndarray:
        return np.isfinite(self.surface)


class _Course:
    """One stream near one grid, with the pixels it can reach."""

    def __init__(self, s: Stream, x: np.ndarray, y: np.ndarray, spacing: float):
        self.s = s
        reach = 14 + 2.2 * float(s.width.max())
        lo, hi = np.array([x[0], y[-1]]) - reach, np.array([x[-1], y[0]]) + reach
        near = np.flatnonzero(((s.xy >= lo) & (s.xy <= hi)).all(1))
        self.any = len(near) > 0
        if not self.any:
            return
        first, last = max(0, near[0] - 6), min(len(s.xy), near[-1] + 7)
        nodes = np.arange(first, last)
        if len(nodes) < 4:
            self.any = False
            return
        run = np.hypot(*np.diff(s.xy[nodes], axis=0).T)
        at = np.concatenate([[0], np.cumsum(np.maximum(run, 1e-3))])
        fine = np.linspace(0, at[-1], max(8, int(at[-1] / max(0.4, 0.6 * spacing))))
        curve = CubicSpline(at, s.xy[nodes])
        self.path, d = curve(fine), curve(fine, 1)
        self.tangent = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        self.run = fine
        self.at = {k: np.interp(fine, at, getattr(s, k)[nodes]) for k in ("width", "level", "bank", "bend", "pool", "riffle")}
        self.mouth = s.xy[-1] if s.joins and last == len(s.xy) else None
        # Pixels within reach, in the window that holds them.
        p_lo, p_hi = self.path.min(0) - reach, self.path.max(0) + reach
        c0, c1 = np.searchsorted(x, [p_lo[0], p_hi[0]])
        r0, r1 = np.searchsorted(-y, [-p_hi[1], -p_lo[1]])
        self.view = (slice(r0, r1), slice(c0, c1))
        if r1 - r0 < 1 or c1 - c0 < 1:
            self.any = False
            return
        # A coarse pass over blocks finds the pixels worth asking about.
        tree = cKDTree(self.path)
        stride = max(1, int(4 / spacing))
        bx, by = x[c0:c1:stride] + (stride - 1) * spacing / 2, y[r0:r1:stride] - (stride - 1) * spacing / 2
        BX, BY = np.meshgrid(bx, by)
        cap = reach + stride * spacing
        far = tree.query(np.column_stack([BX.ravel(), BY.ravel()]), distance_upper_bound=cap)[0].reshape(BX.shape)
        close = np.repeat(np.repeat(np.isfinite(far), stride, 0), stride, 1)[: r1 - r0, : c1 - c0]
        self.rows, self.cols = (a + b for a, b in zip(np.nonzero(close), (r0, c0)))
        points = np.column_stack([x[self.cols], y[self.rows]])
        self.near = tree.query(points, workers=4)[1]
        away = points - self.path[self.near]
        t = self.tangent[self.near]
        self.off = t[:, 0] * away[:, 1] - t[:, 1] * away[:, 0]  # left is positive
        slip = t[:, 0] * away[:, 0] + t[:, 1] * away[:, 1]
        self.along = self.run[self.near] + slip
        # Past an end the distance counts in full.
        self.distance = np.where(np.abs(slip) > 2 * max(0.4, spacing), np.hypot(*away.T), np.abs(self.off))
        self.pick = {k: v[self.near] for k, v in self.at.items()}

    def keep(self, these: np.ndarray):
        """Drop all other pixels."""
        for name in ("rows", "cols", "near", "off", "along", "distance"):
            setattr(self, name, getattr(self, name)[these])
        self.pick = {k: v[these] for k, v in self.pick.items()}

    def smooth_level(self) -> np.ndarray:
        return self.pick["level"] + self.pick["bank"]


def shape_banks(z: np.ndarray, x: np.ndarray, y: np.ndarray, streams: list[Stream], spacing: float, drowned: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    """Lead the ground beside every stream to the height of its banks, except where a lake or the sea lies over it.

    Also returns the pixels between the banks and the streams as ``carve`` takes them.
    """
    z, between = z.copy(), np.zeros(z.shape, bool)
    courses = [c for c in at_once(lambda s: _Course(s, x, y, spacing), reversed(streams)) if c.any]
    for c in courses:
        c.keep(~drowned[c.rows, c.cols])
        half, top = c.pick["width"] / 2, c.smooth_level()
        here = z[c.rows, c.cols]
        blend = np.clip(1.5 + 0.7 * half + 1.7 * np.abs(here - top), 2.0, 13 + 1.6 * half)
        weight = 1 - smoothstep(0, 1, (c.distance - half) / blend)
        z[c.rows, c.cols] = here + (top - here) * weight
        inside = c.distance < np.maximum(half, 0.71 * spacing)
        between[c.rows[inside], c.cols[inside]] = True
    return z, between, courses


def carve(land: np.ndarray, x: np.ndarray, y: np.ndarray, courses: list, climate, spacing: float, seed: int, *, lakes=None, sea=None) -> Water:
    """Cut the beds of all streams into the ground and lay water in them, smaller streams first."""
    bed = land.copy()
    shape = land.shape
    surface = np.full(shape, np.nan)
    flow, foam = np.zeros((*shape, 2)), np.zeros(shape)
    body, channel = np.zeros(shape, np.uint8), np.zeros(shape, bool)
    for c in courses:
        if not len(c.rows):
            continue
        s, rng = c.s, rng_for(seed, "bed", round(float(c.s.xy[0, 0]), 2), round(float(c.s.xy[-1, 1]), 2))
        p, half = c.pick, c.pick["width"] / 2
        # A pixel wider than the channel is lowered by the share of it that the channel takes up.
        share = np.clip(p["width"] / (1.5 * spacing), 0, 1) ** 2
        t = np.where(c.distance > np.abs(c.off) + 1e-6, c.distance * np.sign(c.off + 1e-9), c.off) / half
        if spacing <= 1:
            # Roots hold one stretch of bank and let the next one slump, on either side for itself.
            ragged = fractal_noise(rng, x[c.cols], y[c.rows], max(2.2, 0.9 * float(np.median(c.at["width"]))), 3, 0.55)
            t = t * (1 - FRAY * np.clip(ragged, -1.2, 1.2) * smoothstep(0.3, 0.9, np.abs(t)))
        t = np.clip(t, -1.6, 1.6)
        inside = np.abs(t) < 1
        if not inside.any():
            continue
        rows, cols, t, half, share = c.rows[inside], c.cols[inside], t[inside], half[inside], share[inside]
        p = {k: v[inside] for k, v in p.items()}
        along, near, off = c.along[inside], c.near[inside], c.off[inside]
        height = section(t, p["bend"], p["bank"], p["pool"], p["riffle"])
        calm = smoothstep(0.1, 0.7, np.abs(p["bend"]))
        loose = 1 - t**4
        width = float(np.median(c.at["width"]))
        if not s.still:
            # Bars build up in mid-channel where the current spreads. They are longer than wide and split the flow.
            bars = fractal_noise(rng, along / (3.2 * width) * 10, t * 0.8 * 10, 10.0, 2, 0.5)
            grow = climate.braiding * smoothstep(3.5, 9, p["width"])
            height += grow * loose * (1 - 0.75 * calm) * (p["riffle"] + 0.5 * p["bank"]) * smoothstep(0.35, 1.5, bars + 0.3)
        if spacing <= 0.6:
            stones = fractal_noise(rng, along, off, 0.9, 2, 0.6)
            height += loose * lerp(0.035, 0.012, calm) * min(1.0, 0.5 + width / 10) * stones
        height = np.minimum(height, p["bank"])
        new = p["level"] + height
        new = bed[rows, cols] + (np.minimum(new, bed[rows, cols]) - bed[rows, cols]) * share
        bed[rows, cols] = new
        channel[rows, cols] = True
        if not s.wet:
            continue
        depth = p["level"] - new
        wet = depth > 0.004
        if not wet.any():  # it only grazes the grid with a bank
            continue
        rows, cols, depth, near, t, half = rows[wet], cols[wet], depth[wet], near[wet], t[wet], half[wet]
        calm, along, off = calm[wet], along[wet], off[wet]
        surface[rows, cols] = p["level"][wet]
        kind = POND if s.still else RIVER if width >= RIVER_M else STREAM
        body[rows, cols] = kind
        if s.still:
            flow[rows, cols], foam[rows, cols] = 0, 0
            continue
        speed, slope = _speeds(c, near, depth)
        # The current follows the banks where they draw together or apart.
        lean = np.gradient(c.at["width"] / 2, c.run)[near] * t
        way = c.tangent[near] + lean[:, None] * np.column_stack([-c.tangent[near, 1], c.tangent[near, 0]])
        way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        flow[rows, cols] = speed[:, None] * way
        froude = speed / np.sqrt(G * np.maximum(depth, 0.03))
        streaks = fractal_noise(rng, along * 0.3, off, 0.7, 3, 0.6) if spacing <= 1 else np.zeros(len(along))
        # Air is only drawn in where the flow nears the critical or falls, and it leaves in short streaks.
        white = 0.3 * smoothstep(0.55, 1.3, froude) * (1 - 0.8 * calm) + 0.3 * smoothstep(0.05, 0.2, slope)
        foam[rows, cols] = np.clip(white * np.clip(0.35 + 0.9 * streaks, 0, 1.4), 0, FOAM_MAX)
        if c.mouth is not None:
            near_mouth = np.hypot(x[cols] - c.mouth[0], y[rows] - c.mouth[1]) / (1.2 * half + 1)
            foam[rows, cols] = np.maximum(foam[rows, cols], np.clip(0.14 * np.exp(-(near_mouth**2)) * (0.7 + streaks), 0, FOAM_MAX))
    if lakes is not None:
        level = np.nan_to_num(lakes, nan=-1e9)
        lie = bed < level - 0.01
        # No film of water on level ground beside a lake.
        label, count = ndimage.label(lie)
        if count:
            deepest = ndimage.maximum(level - bed, label, np.arange(count + 1))
            lie &= (np.asarray(deepest) > 0.25)[label]
        # A river keeps its own level until it falls to that of the lake.
        lie &= ~(np.isfinite(surface) & (surface > level + 0.03))
        surface[lie], body[lie] = lakes[lie], POND
        flow[lie] = foam[lie] = 0
    if sea is not None:
        under = bed < sea - 0.005
        # Hollows behind the beach hold no sea.
        label, count = ndimage.label(under)
        if count:
            open_ = np.bincount(label.ravel()) * spacing**2 > 250
            open_[np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))] = True
            open_[0] = False
            under = open_[label]
        flood = under & ~(np.isfinite(surface) & (surface > sea + 0.03))
        surface[flood], body[flood] = sea, SEA
        flow[flood] *= 0.4
        deep = sea - bed
        swash = noise(rng_for(seed, "swash"), x, y, 7.0, 3, 0.6)
        surf = smoothstep(0.08, 0.35, blur((under & (deep > 1.0)).astype(float), 12 / spacing))
        foam[flood] = np.clip(0.5 * surf * np.exp(-((deep / 0.18) ** 2)) * (0.45 + 0.6 * swash), 0, FOAM_MAX)[flood]
    # Streams of slightly different level meet at a confluence. The step dissolves over a metre or two.
    moving = np.isfinite(surface) & (body <= RIVER)
    if moving.any() and spacing <= 1:
        sigma = 0.8 / spacing
        weight = ndimage.gaussian_filter(moving.astype(float), sigma, mode="nearest")
        datum = float(np.nanmin(surface))
        mean = ndimage.gaussian_filter(np.where(moving, surface - datum, 0), sigma, mode="nearest") / np.maximum(weight, 1e-9) + datum
        surface = np.where(moving, mean, surface)
    return dry_out(Water(bed, surface, flow, foam, body, channel))


def thread(w: Water, x: np.ndarray, y: np.ndarray, streams: list[Stream]) -> Water:
    """Keep every running stream whole on a grid whose cells are wider than it is, as a line of water one cell across."""
    cell = float(x[1] - x[0])
    for s in reversed(streams):
        if not s.wet or s.still:
            continue
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(s.xy, axis=0).T))])
        fine = np.linspace(0, run[-1], max(2, int(run[-1] / (0.2 * cell))))
        px, py, level, depth = (np.interp(fine, run, v) for v in (*s.xy.T, s.level, np.maximum(s.riffle, 0.16)))
        q, r = np.round((px - x[0]) / cell).astype(int), np.round((y[0] - py) / cell).astype(int)
        ok = (r >= 0) & (r < len(y)) & (q >= 0) & (q < len(x))
        r, q, level, depth = r[ok], q[ok], level[ok], depth[ok]
        # A step across a corner takes in the cell beside it, so the mesh between the nodes holds no dam.
        turn = np.flatnonzero((np.diff(r) != 0) & (np.diff(q) != 0) & (np.abs(np.diff(r)) + np.abs(np.diff(q)) == 2))
        r, q = np.concatenate([r, r[turn + 1]]), np.concatenate([q, q[turn]])
        level, depth = np.concatenate([level, level[turn + 1]]), np.concatenate([depth, depth[turn + 1]])
        held = w.surface[r, q]
        level = np.where(np.isfinite(held), held, level)
        w.bed[r, q] = np.minimum(w.bed[r, q], level - depth)
        w.surface[r, q], w.body[r, q], w.channel[r, q] = level, np.maximum(w.body[r, q], STREAM), True
    return w


def _speeds(c: _Course, near: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Velocity from the discharge, which every section passes, and Manning's share for the depth. Also the slope."""
    t = np.linspace(-1, 1, 33)[:, None]
    p = c.at
    deep = np.maximum(-section(t, p["bend"], p["bank"], p["pool"], p["riffle"]), 0)
    across = p["width"] / 32
    wetted = deep.sum(0) * across
    carry = (deep ** (5 / 3)).sum(0) * across
    step = float(np.median(np.diff(c.run)))
    reach = 30 * float(np.median(p["width"])) / step
    fall = np.maximum(-np.gradient(p["level"], c.run), 0)
    steep = ndimage.gaussian_filter1d(fall, reach / 3, mode="nearest")
    speed = np.clip(0.22 + 4.5 * np.sqrt(steep), 0.2, 1.7)
    discharge = speed * ndimage.gaussian_filter1d(wetted, reach / 3, mode="nearest")
    return np.clip(discharge[near] * depth ** (2 / 3) / np.maximum(carry[near], 1e-3), 0, 3.6), fall[near]


def dry_out(w: Water) -> Water:
    """Drop the water that the bed has risen through."""
    gone = np.isfinite(w.surface) & ~(w.surface > w.bed + 0.003)
    w.surface[gone] = np.nan
    dry = ~np.isfinite(w.surface)
    w.flow[dry], w.foam[dry], w.body[dry] = 0, 0, 0
    return w


# Results ------------------------------------------------------------------------


def contract(w: Water, climate, datum: float = 0.0) -> HydroContract | None:
    """The water of a tile as it goes into ``tile.json``, or None if the tile is dry."""
    codes = np.unique(w.body[w.wet]).tolist()
    if not codes:
        return None
    murk = {STREAM: climate.turbidity, RIVER: min(1.0, 1.5 * climate.turbidity + 0.05), POND: min(1.0, climate.turbidity + 0.25), SEA: 0.28}
    kinds = {STREAM: "stream", RIVER: "river", POND: "pond", SEA: "sea"}
    bodies = [HydroBody(FIRST_ID + code, code, kinds[code], round(murk[code], 3)) for code in codes]
    return HydroContract(w.surface + datum, w.body, bodies, flow=w.flow, foam=w.foam)


def moisture(w: Water, spacing: float, area: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Soil moisture from 0 to 1: the capillary fringe of open water, and hollows where runoff gathers."""
    index = np.log(np.maximum(area / spacing, 1e-3) / np.maximum(slope, 0.03))
    hollow = blur(smoothstep(5.5, 11.0, index), 2.2 / spacing)
    out = 0.12 + 0.62 * hollow
    if w.wet.any():
        away, nearest = ndimage.distance_transform_edt(~w.wet, return_indices=True)
        above = np.maximum(w.bed - w.surface[tuple(nearest)], 0)
        # Water climbs a few decimetres through sand and silt, and further under a gentle bank.
        out = np.maximum(out, np.exp(-((above / 0.42) ** 1.5)) * np.exp(-away * spacing / 9.0))
        out[w.wet] = 1
    return np.clip(out, 0, 1)


__all__ = ["Stream", "Water", "carve", "contract", "moisture", "section", "shape_banks", "thread", "trace"]
