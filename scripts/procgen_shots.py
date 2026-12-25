#!/usr/bin/env python3
"""Render fixed cameras of a procgen tile and measure them.

Every camera is found from the scene itself, such as "on the main street, 8 m from a junction, looking along it", so
the same shots can be compared between two versions of a layout. The output folder receives one PNG per shot,
``contact_sheet.png`` and ``shots.json`` with the poses, the measurements and the gates they passed or failed.

    python scripts/procgen_shots.py --tile out/tile.json --out shots --set settlement --width 720 --height 450 --spp 16

Orbital frames lie inside the tile, at 30 to 40 cm a pixel under the sun of a morning pass, in the ``maxar`` colour
profile. Arguments after ``--`` go to sierra_tile and win over these defaults, for instance ``-- --sun-elev 12
--atmo-preset golden`` or ``-- --color-profile natural``. One process renders all shots of a run, so the tile
compiles once. At most four runs render at a time on a machine, whoever starts them.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from bigsky import native
from bigsky.procgen.catalog import CATALOG
from bigsky.procgen.contract import HydroContract, RegionContract
from bigsky.procgen.geometry import Box, beyond, resample, rotate
from bigsky.procgen.sky import late_morning
from bigsky.procgen.terrain import Terrain

# After bigsky, which limits the threads of OpenBLAS.
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

SLOTS = 4
EYE_HEIGHT = 1.68
VFOV_DEG = 56.0  # of the street view of sierra_tile
SETS = ("settlement", "water", "forest", "orbital")
DWELLINGS = ("dwelling", "shelter")
ROAD_RANK = ("primary", "secondary", "tertiary", "residential", "service", "track", "path", "footway")
HEADINGS = np.arange(16) * math.pi / 8
ACROSS = math.radians(62)  # heading of an aerial view that shows two sides of most houses
CHIP_GSD = (0.3, 0.4)  # metres a pixel of an orbital frame
PASS_SUN = (54.0, 64.0)  # elevation of the sun in degrees in an orbital frame
SEE_THROUGH = ("chain_link", "barbed_wire", "split_rail", "hose", "ground_cable", "drain")  # lines that do not close a view
# Rays over the frame of a camera, as turns and pitches in radians.
FAN = np.radians([(a, b) for a in np.linspace(-34, 34, 11) for b in (-22, -13, -5, 3, 12)])


@contextlib.contextmanager
def render_slot():
    """Hold one of the machine's render slots. The kernel frees the slot of a process that dies."""
    with contextlib.ExitStack() as held:
        files = [held.enter_context(open(f"/tmp/bigsky_render_slot_{i}.lock", "a")) for i in range(SLOTS)]
        while True:
            for file in files:
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
            time.sleep(0.2 + 0.1 * (os.getpid() % 5))


@dataclass
class Shot:
    name: str
    eye: tuple[float, float, float] | None = None  # None is an orbital frame
    look: tuple[float, float, float] | None = None
    gsd: float | None = None
    pixels: tuple[int, int] | None = None
    sun: tuple[float, float] | None = None  # elevation and azimuth in degrees, where the sun of the tile is too low
    level: bool = False  # taken at eye level
    enclosed: bool = False  # trees or walls may hide the horizon
    note: str = ""


@dataclass
class Survey:
    """The grids and objects of a written tile that cameras are chosen from."""

    path: Path
    tile: dict = field(init=False)

    def __post_init__(self):
        self.tile = json.loads(self.path.read_text(encoding="utf8"))
        folder = self.path.parent
        self.terrain = t = Terrain.from_tile(self.path)
        self.hydro = HydroContract.from_json(self.tile["hydro"], folder=folder) if self.tile.get("hydro") else None
        self.region = RegionContract.from_json(self.tile["region"], folder=folder) if self.tile.get("region") else None
        self.country = None
        if self.region:
            level = self.region.levels[0]
            half, (cx, cy), (rows, cols) = level.half_extent_m, t.center, level.dem.shape
            self.country = Terrain.__new__(Terrain)  # only to sample the grid, without analysing it
            self.country.dem = level.dem.astype(float)
            self.country.bounds = (cx - half, cy - half, cx + half, cy + half)
            self.country.dx, self.country.dy = 2 * half / (cols - 1), 2 * half / (rows - 1)
        self.landcover = None
        if name := self.tile["terrain"].get("landcover_u8"):
            block = self.tile["terrain"]
            shape = [block.get(f"landcover_{k}", block.get(f"albedo_{k}", block[k])) for k in ("rows", "cols")]
            self.landcover = np.fromfile(folder / name, "u1").reshape(shape)
        self.water = t.water_distance < 0
        if self.hydro:
            self.water |= self._resized(np.nan_to_num(self.hydro.surface, nan=-1e6), t.dem.shape, order=0) > t.dem
        self.shore = ndimage.distance_transform_edt(~self.water, sampling=(t.dy, t.dx)) if self.water.any() else None

        # Objects that block a view or a walker, and those that only have a stem.
        self.solids: list[tuple[dict, Box]] = []
        self.trees: list[tuple[float, float, float]] = []  # x, y and crown radius
        self.rocks: list[tuple[dict, Box]] = []
        self.solid = self.water.copy()
        # Upright cylinders that hide what is behind them: x, y, radius, lower and upper end above the ground.
        self.screens: list[tuple[float, float, float, float, float]] = []
        self.walls = np.zeros(t.dem.shape)  # height of the closed lines
        for prop in self.tile.get("props", ()):
            entry = CATALOG.get(prop["plugin"])
            if entry is None:
                continue
            scale, yaw = prop.get("scale", 1.0), math.radians(prop.get("yaw_deg", 0.0))
            w, d, cx, cy = (v * scale for v in entry.footprint_for(prop.get("params", {})))
            dx, dy = rotate(cx, cy, yaw)
            box = Box(prop["x"] + dx, prop["y"] + dy, w / 2, d / 2, math.cos(yaw), math.sin(yaw))
            height = scale * (prop.get("params", {}).get("height", entry.height) if "juvenile" in entry.name else entry.height)
            if entry.category == "tree":
                self.trees.append((prop["x"], prop["y"], entry.crown_radius * scale))
                self._screen_tree(prop["x"], prop["y"], entry.crown_radius * scale, height)
                box = Box(prop["x"], prop["y"], 0.4, 0.4)
            elif entry.category == "geology":
                self.rocks.append((prop, box))
            elif entry.category != "shrub":
                self.solids.append((prop, box))
            else:
                self.screens.append((prop["x"], prop["y"], (w + d) / 4, 0.0, height))
            self._block(box)
        for plant in self.tile.get("vegetation", ()):
            self._screen_tree(plant["x"], plant["y"], plant.get("crown_radius_m", 2.0), plant.get("height_m", 0))
            if plant.get("height_m", 0) >= 4:
                self.trees.append((plant["x"], plant["y"], plant.get("crown_radius_m", 2.0)))
                self._block(Box(plant["x"], plant["y"], 0.4, 0.4))
        for line in self.tile.get("linears", ()):
            points = line["points"] + line["points"][:1] * bool(line.get("closed"))
            for x, y in resample(points, 0.3):
                self._block(box := Box(x, y, 0.15, 0.15))
                if line["kind"] not in SEE_THROUGH:
                    view = t.window(x, y, 0.8)
                    near = beyond(box, t.X[view], t.Y[view]) < 0.4
                    self.walls[view] = np.where(near, np.maximum(self.walls[view], line.get("height_m", 2.0)), self.walls[view])
        self.homes = [(p, b) for p, b in self.solids if CATALOG[p["plugin"]].category in DWELLINGS]
        self.buildings = [(p, b) for p, b in self.solids if CATALOG[p["plugin"]].structure and CATALOG[p["plugin"]].height > 1.6]
        self.room = ndimage.distance_transform_edt(~self.solid, sampling=(t.dy, t.dx))  # metres to the nearest obstacle
        self.roads = [r for r in self.tile.get("roads", ()) if len(r["points_xy"]) > 1]

        self.near_screens = cKDTree(np.array(self.screens)[:, :2]) if self.screens else None
        self.near_solids = cKDTree([(b.x, b.y) for _, b in self.solids]) if self.solids else None
        self._air = None

    def _screen_tree(self, x, y, crown, height):
        """A trunk, and a crown that starts higher up the taller the tree is."""
        self.screens.append((x, y, 0.05 + 0.014 * height, 0.0, height))
        self.screens.append((x, y, crown, (0.0 if height < 4 else 0.1 if height < 20 else 0.35) * height, height))

    @staticmethod
    def _resized(grid, shape, order=1):
        at = np.meshgrid(*(np.linspace(0, n - 1, m) for n, m in zip(grid.shape, shape)), indexing="ij")
        return ndimage.map_coordinates(grid, at, order=order)

    def _block(self, box: Box):
        t = self.terrain
        view = t.window(box.x, box.y, math.hypot(box.hx, box.hy) + 1)
        self.solid[view] |= beyond(box, t.X[view], t.Y[view]) <= 0

    @property
    def centre(self) -> tuple[float, float]:
        """The middle of the built-up ground, or of the tile."""
        built = self.buildings or self.solids
        return tuple(np.median([(b.x, b.y) for _, b in built], axis=0)) if built else self.terrain.center

    @property
    def extent(self) -> float:
        """Radius around the centre that holds most of what is built."""
        built = self.buildings or self.solids
        if len(built) < 3:
            return 0.35 * min(self.terrain.size)
        x, y = self.centre
        return max(20.0, float(np.percentile([math.hypot(b.x - x, b.y - y) for _, b in built], 90)))

    def clear_run(self, x, y, heading, reach: float = 60.0) -> np.ndarray:
        """Free distance from points along a heading, up to the first obstacle or the edge of the tile."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        x0, y0, x1, y1 = self.terrain.bounds
        steps = np.arange(0.5, reach, 0.5)
        px = x[..., None] + steps * np.cos(heading)
        py = y[..., None] + steps * np.sin(heading)
        hit = (px < x0) | (px > x1) | (py < y0) | (py > y1)
        hit |= self.terrain.sample(self.solid.astype(float), px, py) > 0.5
        return np.where(hit.any(-1), steps[hit.argmax(-1)] - 0.5, reach)

    def elevation(self, x, y) -> np.ndarray:
        """Height of the ground, also outside the tile, where the finest level of the region gives it."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        inside = self.terrain.elevation(x, y)
        if self.country is None:
            return inside
        x0, y0, x1, y1 = self.terrain.bounds
        return np.where((x > x0) & (x < x1) & (y > y0) & (y < y1), inside, self.country.sample(self.country.dem, x, y))

    # What hides a view ----------------------------------------------------------------

    def smothered(self, x, y, heading, pitch=-2.0, reach: float = 5.0) -> float:
        """How much of an eye-level frame is filled by things at arm's length: 0 for an open view, 1 for a face in a bush."""
        t = self.terrain
        steps = np.arange(0.15, reach, 0.2)
        turn, rise = heading + FAN[:, 0], FAN[:, 1] + math.radians(pitch)
        px = x + steps * np.cos(turn)[:, None]
        py = y + steps * np.sin(turn)[:, None]
        pz = t.elevation(x, y) + EYE_HEIGHT + steps * np.tan(rise)[:, None] - t.elevation(px, py)
        hit = t.sample(self.walls, px, py) > pz
        if self.near_screens:
            for sx, sy, radius, low, high in (self.screens[k] for k in self.near_screens.query_ball_point((x, y), reach + 6)):
                hit |= ((px - sx) ** 2 + (py - sy) ** 2 < radius**2) & (pz > low) & (pz < high)
        if self.near_solids:
            for prop, box in (self.solids[k] for k in self.near_solids.query_ball_point((x, y), reach + 30)):
                if math.hypot(box.x - x, box.y - y) < reach + math.hypot(box.hx, box.hy):
                    hit |= (beyond(box, px, py) <= 0) & (pz < CATALOG[prop["plugin"]].height * prop.get("scale", 1.0))
        hit &= pz > 0  # the ground itself is what the lower rays should find
        free = np.where(hit.any(1), steps[hit.argmax(1)], reach)
        return float(np.mean(1 - free / reach))

    def _clear_pose(self, x, y, heading, pitch, drift: float) -> tuple[float, float, float]:
        """The nearest pose with nothing right before the lens. A pose that is already free stays as it is."""
        first = self.smothered(x, y, heading, pitch)
        if first < 0.09:
            return x, y, heading
        run = min(8.0, float(self.clear_run(x, y, heading, 12)))
        x0, y0, x1, y1 = self.terrain.bounds
        best = first, x, y, heading
        for r in np.arange(0.0, drift + 0.1, 0.75):
            for a in heading + np.arange(8 if r else 1) * math.pi / 4:
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if r and (not (x0 + 1 < px < x1 - 1 and y0 + 1 < py < y1 - 1) or self.terrain.sample(self.room, px, py) < 0.5):
                    continue
                for turn in np.radians((0, 14, -14, 28, -28)) if drift else (0.0,):
                    if self.clear_run(px, py, heading + turn, 12) < 0.8 * run:
                        continue
                    cost = self.smothered(px, py, heading + turn, pitch) + 0.02 * r + 0.08 * abs(turn)
                    if cost < best[0] - 1e-9:
                        best = cost, px, py, heading + turn
        return best[1:]

    @property
    def air(self) -> np.ndarray:
        """Whether plants fill each cubic metre above the ground, by row, column and height."""
        if self._air is None:
            t = self.terrain
            x0, y0, x1, y1 = t.bounds
            top = max((s[4] for s in self.screens), default=1.0)
            self._air = np.zeros((math.ceil(y1 - y0) + 1, math.ceil(x1 - x0) + 1, math.ceil(top) + 1), bool)
            rows, cols, levels = self._air.shape
            for x, y, radius, low, high in self.screens:
                u, v = x - x0, y - y0
                a, b = max(0, math.floor(v - radius)), min(rows, math.ceil(v + radius) + 1)
                c, d = max(0, math.floor(u - radius)), min(cols, math.ceil(u + radius) + 1)
                e, f = round(low), min(levels, max(round(high), round(low) + 1))
                Y, X, Z = np.ogrid[a:b, c:d, e:f]
                # Crowns narrow to the top, and a thin trunk still fills the cell it stands in.
                taper = 1 - 0.75 * np.clip((Z - low) / max(high - low, 1e-3), 0, 1) ** 1.3
                self._air[a:b, c:d, e:f] |= (X - u) ** 2 + (Y - v) ** 2 <= np.maximum(0.5, radius * taper) ** 2
        return self._air

    def gaze(self, x, y, height, heading, pitch_deg, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Follow the rays of frames taken from points above the ground: free distance, whether each ray ends on the
        ground, and whether on water."""
        t = self.terrain
        x, y, heading = (np.asarray(v, dtype=float)[:, None, None] for v in (x, y, heading))
        steps = np.arange(1.0, reach, 1.0)
        turn, rise = FAN[:, 0][:, None], np.tan(FAN[:, 1] + math.radians(pitch_deg))[:, None]
        px, py = x + steps * np.cos(heading + turn), y + steps * np.sin(heading + turn)
        above = t.elevation(x, y) + height + steps * rise - t.elevation(px, py)
        x0, y0, x1, y1 = t.bounds
        rows, cols, levels = self.air.shape
        out = (px < x0) | (px > x1) | (py < y0) | (py > y1)
        row, col = np.rint(py - y0).astype(int).clip(0, rows - 1), np.rint(px - x0).astype(int).clip(0, cols - 1)
        level = np.rint(above).astype(int)
        leaves = self.air[row, col, level.clip(0, levels - 1)] & (level < levels) & (above > 0.3)
        ground = above <= 0.3
        stop = leaves | ground | out
        end = np.where(stop.any(-1), stop.argmax(-1), len(steps) - 1)
        at = end[..., None]
        landed = np.take_along_axis(ground & ~out, at, -1)[..., 0]
        wet = np.zeros(landed.shape, bool)
        if self.shore is not None:
            i, j = (np.take_along_axis(v, at, -1)[..., 0] for v in (py, px))
            wet = landed & (t.sample(self.water.astype(float), j, i) > 0.5)
        return steps[end], landed, wet

    # Cameras -----------------------------------------------------------------------

    def stand(self, name, x, y, heading, *, pitch=-2.0, enclosed=False, note="", drift=4.5) -> Shot:
        """A person at a point, looking along a heading. Ground that rises ahead lifts the view with it.

        Whoever finds a bough or a wall before their face steps aside, by up to ``drift`` metres.
        """
        t = self.terrain
        x, y, heading = self._clear_pose(x, y, heading, pitch, drift)
        z = t.elevation(x, y) + EYE_HEIGHT
        ahead = 14.0
        slope = (t.elevation(x + ahead * math.cos(heading), y + ahead * math.sin(heading)) + EYE_HEIGHT - z) / ahead
        rise = math.tan(math.radians(pitch)) + float(np.clip(slope, -0.35, 0.35)) * 0.8
        eye = (float(x), float(y), float(z))
        look = (eye[0] + 10 * math.cos(heading), eye[1] + 10 * math.sin(heading), eye[2] + 10 * rise)
        return Shot(name, eye, look, level=True, enclosed=enclosed, note=note)

    def aerial(self, name, x, y, radius, pitch_deg, heading=ACROSS, note="") -> Shot:
        """A drone that looks down at a disc from outside, with the disc filling the frame."""
        pitch = math.radians(pitch_deg)
        distance = 1.15 * radius / math.tan(math.radians(VFOV_DEG / 2)) * (1.0 if pitch_deg > 30 else 0.9)
        z = float(self.terrain.elevation(x, y))
        out = distance * math.cos(pitch) * np.linspace(0.3, 1, 40)

        def clearance(turn):
            """Least height of the line of sight over the ground, from the disc back to the camera."""
            a = heading + turn
            return float((z + out * math.tan(pitch) - self.elevation(x - out * math.cos(a), y - out * math.sin(a))).min())

        # A hillside or its trees may stand in the way, and then the drone looks from the nearest side that is open.
        turns = [k * math.radians(20) * side for k in range(10) for side in (1, -1)]
        turn = next((t for t in turns if clearance(t) > 25), max(turns, key=clearance)) if pitch_deg < 60 else 0.0
        heading += turn
        eye = x - out[-1] * math.cos(heading), y - out[-1] * math.sin(heading)
        height = max(z + distance * math.sin(pitch), float(self.elevation(*eye)) + 6)
        return Shot(name, (float(eye[0]), float(eye[1]), height), (float(x), float(y), z), note=note)

    def junctions(self) -> list[tuple[float, float]]:
        """Where roads meet: the declared junctions, or road ends that touch another road."""
        found = [(j["x"], j["y"]) for j in self.tile.get("junctions", ()) if len(j["roads"]) > 1]
        for a in self.roads if not found else ():
            for end in (a["points_xy"][0], a["points_xy"][-1]):
                for b in self.roads:
                    if b is not a and np.hypot(*(resample(b["points_xy"], 0.5) - end).T).min() < (a["width_m"] + b["width_m"]) / 2:
                        found.append(tuple(end))
                        break
        return found

    def main_road(self) -> dict | None:
        def rank(road):
            kind = road.get("road_class", "")
            length = np.hypot(*np.diff(np.asarray(road["points_xy"]), axis=0).T).sum()
            return (ROAD_RANK.index(kind) if kind in ROAD_RANK else len(ROAD_RANK), -road.get("width_m", 7) * length)

        return min(self.roads, key=rank, default=None)

    def settlement(self) -> list[Shot]:
        if not self.buildings:
            return []
        shots = [
            self.main_street(), self.passage(), self.yard(), self.edge_out(), self.crossing(),
            self.aerial("oblique_45", *self.centre, self.extent, 45), self.low_oblique(*self.centre, self.extent),
        ]  # fmt: skip
        return [s for s in shots if s]

    def low_oblique(self, x, y, radius) -> Shot:
        if (view := self.aisle()) is not None:
            return view
        # The frame reaches 28 degrees above its axis, so a 15 degree pitch leaves room for the horizon.
        return self.aerial("oblique_15", x, y, radius, 15)

    def aisle(self) -> Shot | None:
        """A drone among the trunks of a towering or drowned forest, which from outside is a wall of crowns.

        It flies along a clearing or a slough where the frame holds the floor, the trunks and the crowns.
        """
        t = self.terrain
        heights = [s[4] for s in self.screens[1:] if s[3] > 0]
        if self.buildings or len(heights) < 30 or self.canopy().mean() < 0.5:
            return None
        tall, flooded = float(np.percentile(heights, 90)), float(self.water.mean()) > 0.25
        if tall < 32 and not flooded:
            return None
        height, pitch, reach = (6.5, -9.0, 45.0) if flooded else (min(15.0, 0.3 * tall), -7.0, 70.0)
        # Columns of old trunks make the frame, and in a swamp the trunks and logs that stand in the water.
        trunks = [(s[0], s[1]) for s in self.screens if s[3] == 0 and s[4] > (7 if flooded else 0.7 * tall) and s[2] < 1.5]
        if flooded:
            trunks += [(b.x, b.y) for p, b in self.solids if CATALOG[p["plugin"]].category == "deadwood"]
        stems = np.array(trunks)
        if flooded:
            stems = stems[t.sample(self.water.astype(float), *stems.T) > 0.5]
        x0, y0, x1, y1 = t.bounds
        X, Y = (g.ravel() for g in np.meshgrid(np.arange(x0 + 8, x1 - 8, 3.0), np.arange(y0 + 8, y1 - 8, 3.0)))
        lens = np.rint([Y - y0, X - x0, np.full(len(X), height)]).astype(int)
        free = ~ndimage.binary_dilation(self.air[..., lens[2, 0]], iterations=2)[lens[0], lens[1]]
        X, Y = X[free], Y[free]
        if not len(X):
            return None
        best = None
        for heading in HEADINGS:
            dx, dy = stems[:, 0] - X[:, None], stems[:, 1] - Y[:, None]
            ahead, aside = dx * math.cos(heading) + dy * math.sin(heading), np.abs(dy * math.cos(heading) - dx * math.sin(heading))
            seen = ((ahead > 9) & (ahead < 38) & (aside < 0.7 * ahead)).sum(1)
            for part in np.array_split(np.arange(len(X)), max(1, len(X) // 400)):
                free, landed, wet = self.gaze(X[part], Y[part], height, np.full(len(part), heading), pitch, reach)
                middle = np.abs(FAN[:, 0]) < 0.3
                near = (free < 9).mean(1) + 1.5 * (free[:, middle] < 14).mean(1)
                score = np.minimum(free, 50).mean(1) / 50 + 0.9 * landed.mean(1) + (1.6 * wet.mean(1) if flooded else 0) - near
                score = score + 0.9 * np.minimum(seen[part], 16) / 16
                k = int(score.argmax())
                if best is None or score[k] > best[0]:
                    best = float(score[k]), X[part][k], Y[part][k], heading
        _, x, y, heading = best
        eye = float(x), float(y), float(t.elevation(x, y)) + height
        look = eye[0] + 10 * math.cos(heading), eye[1] + 10 * math.sin(heading), eye[2] + 10 * math.tan(math.radians(pitch))
        return Shot("oblique_15", eye, look, enclosed=True, note="along a slough" if flooded else "along a clearing")

    def chip(self, width: int = 720, height: int = 450) -> Shot:
        """An orbital frame that stays inside the detailed ground, taken on a morning pass."""
        w, h = (0.96 * n for n in self.terrain.size)
        gsd = float(np.clip(min(w / width, h / height), *CHIP_GSD))
        elevation = self.tile.get("atmosphere", {}).get("sun_elevation_deg", 0)
        sky = late_morning("temperate", self.tile.get("seed", 0))
        # Imagery is bought for summer passes, whose sun stands high enough to reach the ground between the crowns.
        sun = None if PASS_SUN[0] <= elevation <= PASS_SUN[1] else (float(np.interp(sky.sun_elevation_deg, (28, 42), PASS_SUN)), sky.sun_azimuth_deg)
        return Shot("chip", gsd=round(gsd, 3), pixels=(min(width, int(w / gsd)), min(height, int(h / gsd))), sun=sun)

    def main_street(self) -> Shot | None:
        road = self.main_road()
        if road is None:
            return None
        path = resample(road["points_xy"], 1.0)
        cx, cy = self.centre
        nodes = [k for x, y in self.junctions() if (d := np.hypot(*(path - (x, y)).T)).min() < 6 for k in [int(d.argmin())]]
        middle = int(np.hypot(*(path - (cx, cy)).T).argmin())
        node = min(nodes, key=lambda k: abs(k - middle)) if nodes else None
        best = None
        for sign in (1, -1):
            k = (node if node is not None else middle) + (8 * sign if node is not None else -10 * sign)
            k = int(np.clip(k, 2, len(path) - 3))
            ahead = path[int(np.clip(k + 12 * sign, 0, len(path) - 1))] - path[k]
            if np.hypot(*ahead) < 3:
                continue
            heading = math.atan2(ahead[1], ahead[0])
            # The way that has more houses along it.
            houses = sum(0 < rotate(b.x - path[k][0], b.y - path[k][1], -heading)[0] < 60 for _, b in self.buildings)
            if best is None or houses > best[0]:
                best = (houses, path[k], heading)
        if best is None:
            return None
        note = "8 m from a junction" if node is not None else "no junction, so near the middle of the street"
        return self.stand("main_street", *best[1], best[2], note=note)

    def _free(self, near: float, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Points of open ground within the built-up area, at least ``near`` from anything."""
        x, y = self.centre
        r = 1.2 * self.extent
        X, Y = (g.ravel() for g in np.meshgrid(np.arange(x - r, x + r, step), np.arange(y - r, y + r, step)))
        x0, y0, x1, y1 = self.terrain.bounds
        inside = (X > x0 + 2) & (X < x1 - 2) & (Y > y0 + 2) & (Y < y1 - 2) & (np.hypot(X - x, Y - y) < r)
        X, Y = X[inside], Y[inside]
        keep = self.terrain.sample(self.room, X, Y) > near
        return X[keep], Y[keep]

    def passage(self) -> Shot | None:
        """The narrowest way between two buildings that a person fits through and can look along."""
        houses = [b for p, b in self.buildings if CATALOG[p["plugin"]].category not in ("security", "fence")]
        X, Y = self._free(0.4, 0.5)
        if len(houses) < 2 or not len(X):
            return None
        near = np.sort([beyond(b, X, Y) for b in houses], axis=0)[:2]
        keep = near[1] < 4
        X, Y, near = X[keep], Y[keep], near[:, keep]
        if not len(X):
            return None
        runs = np.stack([self.clear_run(X, Y, h, 30) for h in HEADINGS])
        width = runs + np.roll(runs, 8, axis=0)
        across = width.argmin(0)
        i = np.arange(len(X))
        ways = np.stack([runs[(across + 4) % 16, i], runs[(across - 4) % 16, i]])
        walled = near[0] + near[1] < width[across, i] + 0.8  # by two buildings, and not by a tree or water
        fits = walled & (width[across, i] >= 0.8) & (ways.max(0) >= 8)
        gap = np.where(fits, width[across, i] - 0.03 * ways.max(0), np.inf)
        k = int(gap.argmin())
        if not math.isfinite(gap[k]):
            return None
        heading = HEADINGS[(across[k] + (4 if ways[0, k] >= ways[1, k] else -4)) % 16]
        back = min(2.0, 0.5 * ways[:, k].min())
        x, y = X[k] - back * math.cos(heading), Y[k] - back * math.sin(heading)
        return self.stand("passage", x, y, heading, enclosed=True, drift=1.5, note=f"{width[across[k], k]:.1f} m wide")

    def yard(self) -> Shot | None:
        """Open ground beside a home, looking at its front."""
        if not self.homes:
            return None
        X, Y = self._free(1.5)
        if not len(X):
            return None
        cx, cy = self.centre
        room = self.terrain.sample(self.room, X, Y)
        near = np.stack([beyond(b, X, Y) for _, b in self.homes])
        off_road = self._road_distance(X, Y) > 4
        fit = np.where(off_road & (near.min(0) < 7) & (room < 7), np.hypot(X - cx, Y - cy) - 4 * room, np.inf)
        k = int(fit.argmin())
        if not math.isfinite(fit[k]):
            return None
        home = self.homes[int(near[:, k].argmin())][1]
        # Step back so that the front fits the frame.
        heading = math.atan2(home.y - Y[k], home.x - X[k])
        back = min(3.0, float(self.clear_run(X[k], Y[k], heading + math.pi, 6)))
        x, y = X[k] - back * math.cos(heading), Y[k] - back * math.sin(heading)
        return self.stand("yard", x, y, heading, enclosed=True)

    def _road_distance(self, x, y) -> np.ndarray:
        if not self.roads:
            return np.full(np.shape(x), np.inf)
        path = np.concatenate([resample(r["points_xy"], 0.5) for r in self.roads])
        return cKDTree(path).query(np.column_stack([x, y]))[0]

    def edge_out(self) -> Shot | None:
        """The last house, with the settlement behind the camera."""
        if not self.buildings:
            return None
        cx, cy = self.centre
        best = None
        for h in HEADINGS:
            out = max((b for _, b in self.buildings), key=lambda b: (b.x - cx) * math.cos(h) + (b.y - cy) * math.sin(h))
            reach = (out.x - cx) * math.cos(h) + (out.y - cy) * math.sin(h) + math.hypot(out.hx, out.hy) + 1
            x, y = cx + reach * math.cos(h), cy + reach * math.sin(h)
            x0, y0, x1, y1 = self.terrain.bounds
            if not (x0 + 2 < x < x1 - 2 and y0 + 2 < y < y1 - 2) or self.terrain.sample(self.room, x, y) < 0.5:
                continue
            view = float(self.clear_run(x, y, h, 200))
            if best is None or view > best[0]:
                best = (view, x, y, h)
        return self.stand("edge_out", *best[1:], pitch=0) if best else None

    def crossing(self) -> Shot | None:
        """A road or a footbridge that meets water, from ten metres before it."""
        if self.shore is None:
            return None
        for road in sorted(self.roads, key=lambda r: -r.get("width_m", 7)):
            path = resample(road["points_xy"], 1.0)
            wet = np.flatnonzero(self.terrain.sample(self.shore, path[:, 0], path[:, 1]) < 0.3)
            if len(wet):
                before, after = max(0, wet[0] - 10), min(len(path) - 1, wet[0] + 6)
                if wet[0] < 4:
                    before, after = min(len(path) - 1, wet[-1] + 10), max(0, wet[-1] - 6)
                heading = math.atan2(*(path[after] - path[before])[::-1])
                return self.stand("crossing", *path[before], heading, pitch=-5, note=road.get("road_class", ""))
        for prop in self.tile.get("props", ()):
            if "bridge" in prop["plugin"]:
                # The deck runs along X or Y by asset, so look across the water from the drier side.
                best = max(HEADINGS, key=lambda h: self._bank_view(prop["x"], prop["y"], h))
                x, y = prop["x"] - 11 * math.cos(best), prop["y"] - 11 * math.sin(best)
                return self.stand("crossing", x, y, best, pitch=-5, note=prop["plugin"])
        return None

    def _bank_view(self, x, y, heading) -> float:
        px, py = x - 11 * math.cos(heading), y - 11 * math.sin(heading)
        return float(min(self.terrain.sample(self.shore, px, py), self.terrain.sample(self.room, px, py)))

    def reach(self) -> tuple[tuple[float, float], float] | None:
        """The middle of the largest body of water in the tile, and the heading its water flows to."""
        t = self.terrain
        if self.shore is None:
            return None
        parts, count = ndimage.label(self.water, np.ones((3, 3)))
        body = parts == 1 + int(np.argmax(ndimage.sum(self.water, parts, range(1, count + 1))))
        # Widest water near the middle of the reach, so that the bank belongs to a proper channel.
        inner = ndimage.distance_transform_edt(body, sampling=(t.dy, t.dx))
        off = np.hypot(t.X - t.center[0], t.Y - t.center[1])
        row, col = np.unravel_index(np.argmax(np.where(body, inner - 0.05 * off, -np.inf)), body.shape)
        x, y = float(t.x[col]), float(t.y[row])
        near = body & (np.hypot(t.X - x, t.Y - y) < 25)
        points = np.column_stack([t.X[near], t.Y[near]])
        axis = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][0] if len(points) > 2 else np.array([1.0, 0])
        heading = math.atan2(axis[1], axis[0])
        if self.hydro is not None and self.hydro.flow is not None:
            u, v = (self._resized(self.hydro.flow[..., k], t.dem.shape)[near].mean() for k in (0, 1))
            downstream = math.cos(heading) * u + math.sin(heading) * v > 0
        else:
            along = (points - (x, y)) @ axis
            downstream = np.polyfit(along, t.dem[near], 1)[0] < 0 if len(points) > 2 else True
        return (x, y), heading if downstream else heading + math.pi

    def bank(self, name: str, turn: float) -> Shot | None:
        """At the water's edge, looking along the channel."""
        if (found := self.reach()) is None:
            return None
        (x, y), flow = found
        t = self.terrain
        x0, y0, x1, y1 = t.bounds
        inside = (t.X > x0 + 2) & (t.X < x1 - 2) & (t.Y > y0 + 2) & (t.Y < y1 - 2)
        cells = np.flatnonzero(inside & (self.shore > 0.6) & (self.shore < 2.5) & (np.hypot(t.X - x, t.Y - y) < 40))
        if not len(cells):
            return None
        cells = np.random.default_rng(0).permutation(cells)[:240]
        near = ndimage.distance_transform_edt(~self.water, sampling=(t.dy, t.dx), return_distances=False, return_indices=True)
        row, col = (g.flat[cells] for g in near)
        X, Y = t.X.flat[cells], t.Y.flat[cells]
        # Every spot looks along the current beside it, turned a little to the water.
        along = np.full(len(cells), flow)
        if self.hydro is not None and self.hydro.flow is not None:
            u, v = (ndimage.gaussian_filter(self._resized(self.hydro.flow[..., k], t.dem.shape), 3 / t.dx)[row, col] for k in (0, 1))
            along = np.where(np.hypot(u, v) > 0.02, np.arctan2(v, u), flow)
        heading = along + turn
        water_side = np.sign(np.cos(heading) * (t.y[row] - Y) - np.sin(heading) * (t.x[col] - X))
        heading += water_side * math.radians(14)
        _, _, wet = self.gaze(X, Y, EYE_HEIGHT, heading, -9, 40.0)
        hidden = np.array([self.smothered(*pose, -9) for pose in zip(X, Y, heading)])
        k = int(np.argmax(3 * wet.mean(1) - 4 * hidden - 0.01 * np.hypot(X - x, Y - y)))
        return self.stand(name, X[k], Y[k], heading[k], pitch=-9, enclosed=True, drift=0)

    def waterside(self) -> list[Shot]:
        if (found := self.reach()) is None:
            return []
        (x, y), flow = found
        shots = [self.bank("bank_downstream", 0.0), self.bank("bank_upstream", math.pi), self.crossing()]
        radius = 0.4 * min(self.terrain.size)
        shots += [self.aerial("bend_overhead", x, y, min(25.0, radius), 80, flow), self.aerial("reach_45", x, y, radius, 45, flow + 0.6)]
        return [s for s in shots if s]

    def canopy(self) -> np.ndarray:
        """Where crowns cover the ground, on the DEM grid."""
        t = self.terrain
        cover = np.zeros(t.dem.shape, bool)
        for x, y, r in self.trees:
            view = t.window(x, y, r)
            cover[view] |= np.hypot(t.X[view] - x, t.Y[view] - y) < r
        return cover

    def forest(self) -> list[Shot]:
        t = self.terrain
        if len(self.trees) < 3:
            return []
        cover = self.canopy()
        pixel = (t.dy, t.dx)
        density = ndimage.gaussian_filter(cover.astype(float), (8 / t.dy, 8 / t.dx), mode="nearest")
        open_ground = ndimage.distance_transform_edt(~cover, sampling=pixel)
        x0, y0, x1, y1 = t.bounds
        inner = np.minimum.reduce([t.X - x0, x1 - t.X, t.Y - y0, y1 - t.Y])
        walkable = (self.room > 1.0) & (inner > 8)
        stems = cKDTree([(x, y) for x, y, _ in self.trees])
        shots = []

        def spot(score):
            row, col = np.unravel_index(np.argmax(np.where(walkable, score, -np.inf)), score.shape)
            return float(t.x[col]), float(t.y[row])

        # Under the closed canopy, where a person sees past the nearest boughs to the trunks behind them.
        # Its frame looks into the tile's own forest, so it stands well away from the border.
        flooded = self.water.mean() > 0.25
        deep = walkable & (inner > 0.18 * min(t.size))
        if flooded:
            deep &= self.shore < 5
        cells = np.flatnonzero(deep & (density > np.quantile(density[deep], 0.3 if flooded else 0.6)) & (open_ground < 1)) if deep.any() else []
        if len(cells):
            cells = np.random.default_rng(0).permutation(cells)[:260]
            X, Y = t.X.flat[cells], t.Y.flat[cells]
            best = None
            for heading in HEADINGS:
                free, _, wet = self.gaze(X, Y, EYE_HEIGHT, np.full(len(X), heading), 2.0, 30.0)
                score = density.flat[cells] + np.minimum(free, 25).mean(1) / 25 - 2 * (free < 3).mean(1) + 4.0 * flooded * (wet & (free > 3)).mean(1)
                score -= (free[:, np.abs(FAN[:, 0]) < 0.3] < 7).mean(1)  # a trunk in the middle hides the stand behind it
                for k in np.argsort(-score)[:4]:
                    value = score[k] - 3 * self.smothered(X[k], Y[k], heading, 2.0)
                    if best is None or value > best[0]:
                        best = value, X[k], Y[k], heading, density.flat[cells[k]]
            _, x, y, heading, cover_here = best
            shots.append(self.stand("closed_stand", x, y, heading, pitch=2, enclosed=True, note=f"{cover_here:.0%} cover within 8 m"))
        x, y = spot(np.minimum(open_ground, inner))
        near = np.asarray(stems.data[stems.query((x, y))[1]])
        shots.append(self.stand("gap", x, y, math.atan2(near[1] - y, near[0] - x), pitch=2, enclosed=True))
        # Between dense and open ground the smoothed cover is steepest.
        south, east = np.gradient(density, *pixel)
        steep = np.hypot(south, east) * (open_ground > 3) * (open_ground < 7)
        x, y = spot(steep)
        into = math.atan2(-t.sample(south, x, y), t.sample(east, x, y))
        shots.append(self.stand("edge", x, y, into + math.radians(35), pitch=1, enclosed=True))
        if bank := self.bank("stream_bank", 0.0):
            shots.append(bank)
        if self.rocks:
            _, box = max(self.rocks, key=lambda item: item[1].hx * item[1].hy)
            reach = math.hypot(box.hx, box.hy) + 5
            heading = max(HEADINGS, key=lambda h: self._bank_view_free(box, h, reach))
            x, y = box.x - reach * math.cos(heading), box.y - reach * math.sin(heading)
            shots.append(self.stand("outcrop", x, y, heading, pitch=-1, enclosed=True))
        radius = 0.4 * min(t.size)
        return shots + [self.low_oblique(*t.center, radius), self.aerial("oblique_45", *t.center, radius, 45)]

    def _bank_view_free(self, box: Box, heading: float, reach: float) -> float:
        """How open a spot in front of a rock is, preferring to look uphill at it."""
        t = self.terrain
        x, y = box.x - reach * math.cos(heading), box.y - reach * math.sin(heading)
        x0, y0, x1, y1 = t.bounds
        if not (x0 + 1 < x < x1 - 1 and y0 + 1 < y < y1 - 1):
            return -math.inf
        return min(3.0, float(t.sample(self.room, x, y))) + 0.3 * (t.elevation(box.x, box.y) - t.elevation(x, y))

    def shots(self, wanted, width: int = 720, height: int = 450) -> list[Shot]:
        makers = {
            "settlement": self.settlement, "water": self.waterside, "forest": self.forest,
            "orbital": lambda: [self.chip(width, height)],
        }  # fmt: skip
        found: dict[tuple, Shot] = {}  # by pose, since two sets can share a view
        for name in wanted:
            for shot in makers[name]():
                pose = shot.eye, shot.look, shot.gsd
                found.setdefault(pose, Shot(**{**vars(shot), "name": f"{name}_{shot.name}"}))
        return list(found.values())

    # Measurements of the tile ------------------------------------------------------

    def seam(self) -> float | None:
        """Largest height step in metres between the tile's border and the finest level of the region."""
        if self.country is None:
            return None
        t = self.terrain
        border = np.zeros(t.dem.shape, bool)
        border[[0, -1]] = border[:, [0, -1]] = True
        return float(np.abs(self.country.sample(self.country.dem, t.X[border], t.Y[border]) - t.dem[border]).max())

    def painted_bed(self) -> int | None:
        """Landcover samples under the water of ``hydro`` that are painted as water."""
        if self.hydro is None or self.landcover is None:
            return None
        surface = np.nan_to_num(self.hydro.surface, nan=-1e6)
        shape = self.landcover.shape
        wet = self._resized(surface, shape, order=0) > self._resized(self.terrain.dem, shape)
        return int((wet & (self.landcover == 4)).sum())

    def facades(self) -> dict | None:
        """How often adjacent dwellings look the same, and the share of the most common model."""
        if len(self.homes) < 2:
            return None

        def model(p):
            return json.dumps([p["plugin"], p.get("seed"), p.get("params", {})], sort_keys=True)

        def door(p):
            at = p.get("params", {}).get("door_position")
            return None if at is None else min(2, int(3 * at))  # left, middle or right

        pairs = same_model = same_seed = same_door = 0
        for i, (p, a) in enumerate(self.homes):
            for q, b in self.homes[i + 1 :]:
                if math.dist((a.x, a.y), (b.x, b.y)) - max(a.hx, a.hy) - max(b.hx, b.hy) > 5:
                    continue
                pairs += 1
                same_model += model(p) == model(q)
                first, second = (x.get("params", {}).get("facade_seed") for x in (p, q))
                same_seed += first is not None and first == second
                same_door += door(p) is not None and door(p) == door(q)
        count = Counter(model(p) for p, _ in self.homes)
        return {
            "dwellings": len(self.homes), "models": len(count), "largest_share": count.most_common(1)[0][1] / len(self.homes),
            "adjacent_pairs": pairs, "same_model": same_model, "same_facade_seed": same_seed, "same_door_class": same_door,
        }  # fmt: skip


def measure_image(path: Path) -> dict:
    """Luminance of the displayed picture, from 0 to 1."""
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=float) / 255
    y = rgb @ (0.2126, 0.7152, 0.0722)
    return {"median": round(float(np.median(y)), 3), "p99_5": round(float(np.percentile(y, 99.5)), 3), "dark": round(float((y < 0.05).mean()), 4)}


def gate(value, passed: bool) -> dict:
    return {"value": value, "passed": bool(passed)}


def image_gates(shot: Shot, measured: dict) -> dict:
    if shot.eye is None:
        return {}
    gates = {
        "median": gate(measured["median"], 0.35 <= measured["median"] <= 0.60),
        "p99_5": gate(measured["p99_5"], measured["p99_5"] > 0.80),
        "dark": gate(measured["dark"], measured["dark"] < 0.05),
    }
    if shot.level and not shot.enclosed:
        gates["horizon_m"] = gate(measured["farthest_surface_m"], measured["farthest_surface_m"] > 1500)
    return gates


def arguments(shot: Shot, tile: Path, work: Path, options) -> list:
    args = ["--tile", tile, "--out", work, "--spp", options.spp]
    if shot.eye is None:
        args += ["--views", "orbital", "--gsd", shot.gsd, "--sensor-profile", "naip", "--color-profile", "maxar"]
        if shot.pixels:
            args += ["--width", shot.pixels[0], "--height", shot.pixels[1]]
        if shot.sun:
            args += ["--sun-elev", round(shot.sun[0], 2), "--sun-azim", round(shot.sun[1], 2)]
    else:
        pose = [",".join(f"{c:.3f}" for c in p) for p in (shot.eye, shot.look)]
        args += ["--views", "street", "--width", options.width, "--height", options.height, "--dataset",
                 "--cam-pos", pose[0], "--cam-look", pose[1]]  # fmt: skip
    return [*args, *options.native]


def render(shots: list[Shot], tile: Path, out: Path, options) -> list[dict]:
    """Render the shots with one process, which compiles the tile once, and measure them."""
    with tempfile.TemporaryDirectory(prefix=".shots_", dir=out) as folder:
        work = {shot.name: Path(folder) / shot.name for shot in shots}
        args = []
        for shot in shots:
            args += ["--next"] * bool(args) + arguments(shot, tile, work[shot.name], options)
        with render_slot():
            native.run("sierra_tile", args)
        return [measure(shot, work[shot.name], out) for shot in shots]


def measure(shot: Shot, work: Path, out: Path) -> dict:
    """Move the images of a shot from its work folder to the output folder and measure them."""
    report = {**{k: v for k, v in vars(shot).items() if v is not None}, "images": []}
    if shot.eye is None:
        for band in ("rgb", "cir", "ndvi"):
            (work / f"orbital_{band}.png").replace(path := out / f"{shot.name}_{band}.png")
            report["images"].append(path.name)
    else:
        (work / "street_rgb.png").replace(path := out / f"{shot.name}.png")
        report["images"].append(path.name)
        farthest = json.loads((work / "manifest.json").read_text(encoding="utf8"))["depth_max_m"]
        report |= measure_image(path) | {"farthest_surface_m": round(farthest, 1)}
    return report | {"gates": image_gates(shot, report)}


def tile_gates(survey: Survey) -> dict:
    gates = {}
    if (seam := survey.seam()) is not None:
        gates["seam_m"] = gate(round(seam, 4), seam <= 0.02)
    if (bed := survey.painted_bed()) is not None:
        gates["bed_painted_water"] = gate(bed, bed == 0)
    if facades := survey.facades():
        passed = facades["largest_share"] <= max(0.04, 1 / facades["dwellings"]) and not any(
            facades[k] for k in ("same_model", "same_facade_seed", "same_door_class")
        )
        facades["largest_share"] = round(facades["largest_share"], 3)
        gates["facades"] = gate(facades, passed)
    return gates


def show(name: str, gates: dict):
    marks = "  ".join(f"{key} {g['value']}{'' if g['passed'] else ' FAIL'}" for key, g in gates.items())
    print(f"{name:32s} {marks or '-'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", dest="sets", action="append", choices=[*SETS, "all"], help="May be repeated. Default: settlement")
    parser.add_argument("--only", metavar="NAMES", help="Comma-separated shots of the sets, such as settlement_yard")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=450)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--list", action="store_true", help="Print the cameras without rendering them")
    parser.add_argument("native", nargs="*", metavar="-- ARGS", help="Further arguments of sierra_tile")
    options = parser.parse_args()

    survey = Survey(options.tile)
    wanted = options.sets or ["settlement"]
    shots = survey.shots(SETS if "all" in wanted else dict.fromkeys(wanted), options.width, options.height)
    if options.only:
        names = set(options.only.split(","))
        if unknown := names - {s.name for s in shots}:
            parser.error(f"this tile has no shot {', '.join(sorted(unknown))}; choose from {', '.join(s.name for s in shots)}")
        shots = [s for s in shots if s.name in names]
    if not shots:
        parser.error("this tile has nothing that these sets show")
    if options.list:
        for shot in shots:
            print(f"{shot.name:32s} eye {shot.eye} look {shot.look} {shot.note}")
        return
    options.out.mkdir(parents=True, exist_ok=True)

    report = {"tile": str(options.tile.resolve()), "gates": tile_gates(survey), "shots": []}
    show("tile", report["gates"])
    for shot in render(shots, options.tile, options.out, options):
        report["shots"].append(shot)
        show(shot["name"], shot["gates"])
    panels = [native.Panel(Path(image).stem, options.out / image) for shot in report["shots"] for image in shot["images"]]
    native.contact_sheet(panels, options.out / "contact_sheet.png", title=survey.tile.get("tile_id", options.tile.parent.name), columns=3)
    (options.out / "shots.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")
    gates = [g for block in (report, *report["shots"]) for g in block["gates"].values()]
    print(f"{sum(g['passed'] for g in gates)} of {len(gates)} gates passed. {options.out / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
