"""Standard-gauge receiving tracks and electrified double track on a level yard bench."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np

from .geometry import Box, beyond, smoothstep
from .site import Anchor, Site

# Permanent::plainLine sweeps the section from 4 mm below the 19 mm plate.
_HEAD = 0.019 - 0.004 + 0.1862
RAIL_TOP = 0.42 + _HEAD
_PORTAL_TOP = 0.30 + _HEAD
_PLAIN = "ballasted_rail_track_section"
# Distance from origin to the pulling face, without the plugins' optional track overhang.
_HALF = {
    "diesel_electric_locomotive": 11.27,
    "double_stack_intermodal_wellcar": 10.5,
    "rail_boxcar_50ft": 8.25,
    "covered_grain_hopper_car": 8.68,
    "open_coal_gondola_car": 8.05,
    "rail_tank_car_dot111": 8.75,
    "commuter_rail_coach": 12.7,
    "high_speed_passenger_train_car": 12.935,
    "rail_maintenance_tamper": 8.1,
}
FREIGHT = (
    "diesel_electric_locomotive",
    "double_stack_intermodal_wellcar",
    "rail_boxcar_50ft",
    "covered_grain_hopper_car",
    "open_coal_gondola_car",
    "rail_tank_car_dot111",
)


class RailYard:
    """Chainage increases north. Lay roads first, then reserve and build the right of way."""

    def __init__(self, site: Site, x: float, south: float, north: float, *, electric: bool = False, scale: float = 1.0, through=False):
        if scale <= 0 or north - south < 80 * scale:
            raise ValueError("A yard needs at least 80 metres of track at model scale")
        self.site, self.scale = site, scale
        self.x, self.south, self.north = x / scale, south / scale, north / scale
        t = site.terrain
        bed = Box(x + (0 if electric else 2.2 * scale), (south + north) / 2, 9 * scale, (north - south) / 2)
        if south < t.bounds[1] + 4 or north > t.bounds[3] - 4 or not site.inside(bed, 3):
            raise ValueError("Rail formation needs room for the transition to ungraded ground")
        t.grade(bed, 6, 0)
        # A positive lift disables the compiler’s per-model embedment. Even on a
        # flat bed, ballast stones would otherwise pull individual sections down.
        self.datum = t.elevation(x, bed.y) + 0.001
        site.platforms.append(bed)
        site.solids.add(bed)
        site.spread(bed, 1.8, gravel=0.72, wear=0.59, clear=1)
        if through:
            # Keep the surveyed rim intact. Carry the yard datum to the last
            # interior DEM post, including the westward fan of loading tracks.
            left = 9 if electric else 20
            bed = Box(x + (9 - left) * scale / 2, t.center[1], (left + 9) * scale / 2, t.size[1] / 2)
            distance = beyond(bed, t.X, t.Y)
            inside = (t.Y > t.bounds[1]) & (t.Y < t.bounds[3]) & (t.X > t.bounds[0]) & (t.X < t.bounds[2])
            t.dem += (self.datum - 0.001 - t.dem) * smoothstep(9, 0, distance) * inside
            site.platforms.append(bed)
            site.spread(bed, 3, wear=0.8, gravel=0.85, clear=7)
            self.south = (t.bounds[1] + 0.51) / scale
            self.north = (t.bounds[3] - 0.51) / scale
            if site.region:
                for level in site.region.levels:
                    if level.tree_density is None:
                        continue
                    axis = np.linspace(-level.half_extent_m, level.half_extent_m, len(level.dem))
                    strip = smoothstep(27, 12, abs(axis - bed.x) - bed.hx)
                    length = smoothstep(480, 300, abs(axis) - bed.hy)
                    level.tree_density *= 1 - length[:, None] * strip
        self.limits = {}
        self.occupied = {0: [], 1: []}
        if electric:
            self._electrify(through)
        else:
            self._receiving((south + north) / (2 * scale) if through else None)

    def _place(self, name, x, y, yaw=0.0, *, height=0.0, role="rail", **params):
        v = self.site.pool.variants(name)[0]
        if name == _PLAIN:
            v = replace(v, footprint=(5, params["length"], 0, 0))
        v = replace(v, params={**v.params, **params})
        x, y = x * self.scale, y * self.scale
        p = self.site.place(name, x, y, yaw, scale=self.scale, variant=v, role=role, over=True)
        if p is None:
            raise ValueError(f"{name} outside the rail reservation at {(x, y)}")
        # These are components of one assembly. Individual foundation pads would move
        # the steel independently, particularly under the shorter crossing sleepers.
        p.align = p.pad = False
        p.lift = self.datum + height * self.scale - self.site.terrain.elevation(x, y)
        return p

    def _plain(self, x, start, end):
        if end - start < 1e-5:
            return
        if end - start < 6:
            raise ValueError("Leave at least six metres of plain line between rail fittings")
        count = math.ceil((end - start) / 22)
        pitch = (end - start) / count
        for i in range(count):
            self._place(_PLAIN, x, start + (i + 0.5) * pitch, length=round(pitch, 3))

    def _base(self, x, y, width, length, rise):
        """Bring the ground up to the short sleepers and the ends of the road ramps."""
        t = self.site.terrain
        x, y, width, length, rise = (v * self.scale for v in (x, y, width, length, rise))
        view = t.window(x, y, max(width, length) + 5)
        w = (1 - smoothstep(width, width + 4, np.abs(t.X[view] - x))) * (1 - smoothstep(length, length + 1, np.abs(t.Y[view] - y)))
        # The prism reaches below grade. Raise only the shoulders under the
        # mast footings and road approaches, keeping the track bed level.
        inner = 1.4 if rise > 0.2 * self.scale else 3.65
        shoulder = smoothstep(inner, inner + 1.1, np.abs(t.X[view] - x) / self.scale)
        t.dem[view] += rise * w * shoulder * t.inland(view)

    def _crossings(self, x):
        x *= self.scale
        for road in self.site.roads:
            for (a, b), (c, d) in pairwise(road["points_xy"]):
                if min(a, c) <= x < max(a, c):
                    y = b + (d - b) * (x - a) / (c - a)
                    if self.south < y / self.scale < self.north:
                        yield y / self.scale

    def _branch(self, x, y, spacing):
        """Follow the turnout frog tangent, then ease into parallel track."""
        slope = 4 * 0.7548 / (6.05 + 7.3)
        offset = 2 * 0.7548 + slope * (9 - 6.05)
        angles = [math.atan(slope) * fraction / 6 for fraction in (5, 3, 1)]
        length = (4.4 - offset) / sum(map(math.sin, angles))
        sign = math.copysign(1, spacing)
        x += sign * offset
        if abs(spacing) > 4.4:
            dx = spacing - sign * 4.4
            dy = dx / slope
            self._place(_PLAIN, x + dx / 2, y + dy / 2, -math.atan(slope), length=round(math.hypot(dx, dy), 3))
            x += dx
            y += dy
        for angle in angles:
            dx, dy = sign * length * math.sin(angle), sign * length * math.cos(angle)
            self._place(_PLAIN, x + dx / 2, y + dy / 2, -angle, length=round(length + 0.065, 3))
            x += dx
            y += dy
        return y

    def _receiving(self, centre):
        through = centre is not None
        x, end = self.x, self.south
        for y in sorted(set(self._crossings(x))):
            self._plain(x, end, y - 8)
            self._base(x, y, 11.2, 7, RAIL_TOP - 0.27)
            # Crossing::turn rotates the permanent way onto X before adding the road.
            self._place("railroad_grade_crossing_gate", x, y, math.pi / 2, height=RAIL_TOP - 0.27, gate_angle=82)
            end = y + 8
        toe = end + 12
        self._plain(x, end, toe)
        self._place("rail_turnout_switch_section", x, toe + 9, route="main")
        y = self._branch(x, toe + 18, 4.4)
        stop = self.north - (28 if through else 14)
        start = toe + 18
        if through:
            # Two trailing switches send southbound cuts to the freight doors.
            # Continue each frog on its tangent before easing back to parallel.
            for top, spacing, bottom in ((centre + 80, 9, centre - 85), (centre + 110, 16, centre - 96)):
                self._plain(x, start, top - 18)
                self._place("rail_turnout_switch_section", x, top - 9, math.pi, route="main")
                start = top
                branch_y = self._branch(x, top - 18, -spacing)
                self._plain(x - spacing, bottom, branch_y)
                track = len(self.occupied)
                self.limits[track] = (x - spacing, bottom, branch_y)
                self.occupied[track] = []
        self._plain(x, start, stop)
        self._plain(x + 4.4, y, stop)
        self._base(x + 2.2, stop + 7, 9, 6, RAIL_TOP - _PORTAL_TOP)
        self._place("rail_signal_gantry_bridge", x + 2.2, stop + 7, height=RAIL_TOP - _PORTAL_TOP, aspect="stop")
        for i in (0, 1):
            self._plain(x + 4.4 * i, stop + 14, self.north)
        self.limits.update({0: (x, toe + 18, stop), 1: (x + 4.4, y, stop)})

    def _electrify(self, through):
        x = self.x
        if next(self._crossings(x), None) is not None:
            raise ValueError("Route the access road clear of the twin-track portals")
        count = max(1, round((self.north - self.south - 14) / 50))
        inset = 17 if through else 7
        portals = np.linspace(self.south + inset, self.north - inset, count + 1).tolist()
        rise = RAIL_TOP - _PORTAL_TOP
        for y in portals:
            self._base(x, y, 7, 6, rise)
            self._place("rail_catenary_portal_mast", x, y, height=rise)
        for i, side in enumerate((-1, 1)):
            track = x + side * 2.1
            self.limits[i] = (track, self.south, self.north)
            self._plain(track, self.south, portals[0] - 7)
            self._plain(track, portals[-1] + 7, self.north)
            for a, b in pairwise(portals):
                self._plain(track, a + 7, b - 7)
                self._catenary(side, a + 7, b - 7)

    def _catenary(self, side, start, end):
        # Seven metres on each side of a mast are already in the portal model.
        # Continue its four parabolas between those ends, including wire stagger.
        s = self.scale
        base = self.datum + (RAIL_TOP - _PORTAL_TOP) * s
        fraction = 7 / 50
        sag_factor = ((end - start) / 50) ** 2

        def point(offset, y, height):
            return Anchor((self.x + side * offset) * s, y * s, base + height * s)

        def run(offset, height, sag, radius):
            ends = [point(offset, y, height) for y in (start, end)]
            self.site.span("hv", *ends, cables=1, sag_m=round(sag * s, 3), cable_radius_m=radius * s)

        tail = 4 * fraction * (1 - fraction)
        run(6.46, 8.24 - 1.1 * tail, 1.1 * sag_factor, 0.0105)
        run(5.5, 8.075 - 1.1 * tail, 1.1 * sag_factor, 0.0105)
        contact, messenger = 5.62, 6.72 - 0.82 * tail
        sag = 0.82 * sag_factor
        run(2.244, contact, 0, 0.0085)
        run(2.12, messenger, sag, 0.0085)
        divisions = math.ceil((end - start) / 5)
        for i in range(1, divisions):
            t = i / divisions
            y = start + (end - start) * t
            top = point(2.12, y, messenger - 4 * sag * t * (1 - t))
            self.site.span("hv", top, point(2.244, y, contact), cables=1, sag_m=0, cable_radius_m=0.0042 * s)
        # Each balance weight pulls towards one adjacent messenger.
        a, b = (start, end) if side < 0 else (end, start)
        self.site.span("hv", point(4.55, a, 6.36), point(2.12, b, messenger), cables=1, sag_m=0.3 * s, cable_radius_m=0.0085 * s)

    def consist(self, track: int, cars, *, position=0.5, reverse=False):
        """Couple a cut of cars head first, using a fraction of available slack as the stopping point."""
        x, start, stop = self.limits[track]
        length = 2 * sum(_HALF[name] for name in cars)
        slack = stop - start - length
        if slack < 0 or not 0 <= position <= 1:
            raise ValueError("Consist outside clear track")
        direction = -1 if reverse else 1
        cursor = (start if reverse else stop) - direction * slack * position
        lo, hi = sorted((cursor, cursor - direction * length))
        if any(lo < b and hi > a for a, b in self.occupied[track]):
            raise ValueError("Another cut occupies that track")
        self.occupied[track].append((lo, hi))
        for i, name in enumerate(cars):
            half = _HALF[name]
            params = {"track": 0}
            if name == "rail_tank_car_dot111" and (i + self.site.seed) % 4 == 0:
                params["color"] = "white"
            if name == "double_stack_intermodal_wellcar" and i % 2 == 0:
                params.update(color="oxide", stack=1)
            if name == "high_speed_passenger_train_car":
                params["pantograph"] = 0.446  # carbon strip 5.119 m above steel
            if name == "commuter_rail_coach":
                params["car_number"] = str(7200 + self.site.seed % 70 + track * 10 + i)
            self._place(name, x, cursor - direction * half, direction * math.pi / 2, height=RAIL_TOP, role="rolling_stock", **params)
            cursor -= direction * 2 * half
