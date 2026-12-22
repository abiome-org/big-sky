"""Hillside extraction benches, a working river valley and a severed mountain road."""

from __future__ import annotations

import itertools
import math

import numpy as np

from ..contract import HydroBody, HydroContract
from ..dressing import ConstructionYard, MotorPool, Zone, dress
from ..earthwork import Earthwork
from ..geometry import (
    Box,
    beyond,
    lerp,
    polyline_nearest,
    resample,
    resolve_density,
    rotate,
    smooth_line,
    smoothstep,
)
from ..ground import GroundCover
from ..networks import build_perimeter, route_camp_cables
from ..site import Site


def _uphill(t):
    # Fit the hillside at the scale of the cut, ignoring outcrops at the origin.
    x, y = t.center
    reach = min(t.size) * 0.34
    east = t.elevation(x + reach, y) - t.elevation(x - reach, y)
    north = t.elevation(x, y + reach) - t.elevation(x, y - reach)
    return math.atan2(-east, north)


class _Works:
    """Stationing relative to the face or dam. One frame for grading, traffic and equipment."""

    def __init__(self, site, origin, yaw, scale):
        self.site, self.t = site, site.terrain
        self.origin, self.yaw, self.scale = origin, yaw, scale
        self.x, self.y = rotate((self.t.X - origin[0]) / scale, (self.t.Y - origin[1]) / scale, -yaw)
        self.inland = self.t.inland()

    def xy(self, x, y):
        a, b = rotate(x * self.scale, y * self.scale, self.yaw)
        return self.origin[0] + a, self.origin[1] + b

    def line(self, *points):
        return [self.xy(*p) for p in points]

    def box(self, x, y, width, depth):
        return Box(*self.xy(x, y), width * self.scale / 2, depth * self.scale / 2, math.cos(self.yaw), math.sin(self.yaw))

    def earth(self, level, weight):
        self.t.dem[:] = lerp(self.t.dem, level, weight * self.inland)

    def apron(self, x, y, width, depth, level, *, gravel=0.72, blend=14):
        box = self.box(x, y, width, depth)
        rim = beyond(box, self.t.X, self.t.Y) / self.scale
        self.earth(level, smoothstep(blend, 0, rim))
        self.site.platforms.append(box)
        self.site.spread(box, 4, wear=0.74, gravel=gravel, clear=1.2)

    def put(self, name, x, y, degrees=0, *, size=1, own=False, level=None, **params):
        # These positions include vehicles on roadbeds and plant spanning water.
        # Reserve them for subsequent dressing and forest recruitment.
        variant = self.site.pool.variants(name, lambda r, i: (params, {}), group=str(params), size=1)[0] if params else None
        p = self.site.place(
            name, *self.xy(x, y), self.yaw + math.radians(degrees), scale=self.scale * size, own_ground=own, over=True, variant=variant
        )
        if p is None:
            raise ValueError(f"Insufficient space for {name} on this tile")
        self.site.solids.add(p.box, 0.35)
        self.site.spread(p.box, 1.5, wear=0.8, clear=0.6)
        p.pad = False  # the entire yard was graded together, including the gaps
        if level is not None:
            p.align = False
            p.lift = float(level - self.t.elevation(p.x, p.y))
        elif p.asset.category in ("vehicle", "machine") or name == "roadwork_barricade_cone_zone":
            p.align = True
            self.t.grade(p.box, 1.4)
            p.lift = 0
        return p

    def road(self, points, width, *, turning="bulb", material="gravel_road"):
        return {
            "points_xy": smooth_line(self.line(*points), step=3, sigma=1.45),
            "width_m": width * self.scale,
            "road_class": "track",
            "surface": "ground",
            "material": material,
            "turning": turning,
        }

    def tracks(self, points, gauge, width, gravel):
        path = np.array(smooth_line(self.line(*points), step=1.2, sigma=2))
        tangent = np.gradient(path, axis=0)
        normal = tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
        for side in (-1, 1):
            self.site.path(path + side * normal * self.scale * gauge / 2, width * self.scale, 1, gravel=gravel)

    def barrier(self, kind, *points, **options):
        line = self.line(*points)
        self.site.linear(kind, line, **options)
        self.site.path(line, 0.85, 0.68)
        for x, y in resample(line, 1.5):
            self.site.solids.add(Box(x, y, 0.6, 0.6), 0.2)


def build_quarry_mine_site(site: Site, density: float, *, extent=None) -> dict:
    density = resolve_density(density)
    t, rng = site.terrain, site.rng("quarry")
    w = _Works(site, t.center, _uphill(t), min(1, min(t.size) / 226, (extent or 100) / 100))
    s = w.scale
    floor = float(np.median(t.dem[(abs(w.x) < 60) & (abs(w.y) < 45)]))
    rise = s * rng.uniform(6, 9)
    crest = np.median(t.dem[(abs(w.x + 18) < 40) & (abs(w.y - 76) < 8)])
    bench = min(floor + rise, crest - 10 * s)
    floor = bench - rise
    # The road climbs the long side of the cut before turning along the face.
    w.apron(0, -31, 130, 68, floor, blend=26)
    w.apron(4, 49, 132, 42, bench, gravel=0.47, blend=17)
    # The face follows a single horseshoe around the digging floor. Break
    # the contour at the east ramp, leaving room for the headframe foundation.
    x, y = w.x, w.y
    rough = 1.3 * site.broad + 0.42 * site.fine
    arc = np.hypot((x + 9) * 0.83, y + 14) - 74 + rough
    face = np.minimum(arc, y - 31 + rough)
    face = np.minimum(face, y - 63 + rough) * smoothstep(16, 28, x) + face * smoothstep(28, 16, x)
    lifts = sum(height * smoothstep(start, start + 2.8, face) for start, height in ((0, 3.6), (6, 3.1), (13, 4.5)))
    cut = smoothstep(30, 17, face) * smoothstep(29, 39, y) * smoothstep(89, 75, abs(x))
    w.earth(bench + s * (lifts + 0.23 * site.fine), cut)
    site.cleared |= cut > 0.16
    site.wear = np.maximum(site.wear, cut * 0.98)
    site.gravel = np.maximum(site.gravel, cut * np.clip(0.72 + 0.15 * site.broad, 0, 1))

    # The blasted face looks down local +Y. Bed its toe at yard grade and
    # bring the contour back up behind the crest and the slumped shoulders.
    u, v = x + 15, y - 64
    shoulder = smoothstep(9, 17, abs(u))
    fill = 10.4 * smoothstep(5 - 8 * shoulder, 11 - 5 * shoulder, v + rough * 0.3)
    w.earth(bench + s * fill, smoothstep(21, 14, abs(u)) * smoothstep(-10, -5, v) * smoothstep(19, 12, v))
    w.put("quarry_benched_rock_wall", -15, 64, 180, own=True, level=bench + 0.02)
    for i in range(32):
        u = rng.uniform(-66, 16)
        if abs(u + 15) < 8:
            continue
        v = math.sqrt(74**2 - ((u + 9) * 0.83) ** 2) - 14 + rng.uniform(-2, 5)
        w.put("granite_outcrop", u, v, rng.uniform(0, 360), size=rng.uniform(0.28, 0.86))

    haul = [
        (-260, 20),
        (-105, -20),
        (-83, -38),
        (-62, -42),
        (-21, -41),
        (35, -42),
        (60, -34),
        (73, -13),
        (72, 16),
        (56, 36),
        (25, 39),
        (-35, 39),
    ]
    ramp = smooth_line(haul[5:-1], step=2, sigma=2)
    d, station, _ = polyline_nearest(ramp, x, y)
    length = np.hypot(*np.diff(ramp, axis=0).T).sum()
    w.earth(floor + rise * station / length, smoothstep(18, 7, d))
    Earthwork.build(site, [w.road(haul, 13)], rain=0.22)
    w.tracks(haul[1:], 5.9, 1.45, 0.88)
    w.barrier("guard_rail", (49, -46), (67, -39), (81, -15), (80, 19), (61, 42), (48, 45))
    w.barrier("guard_rail", (45, 29), (30, 29), (-9, 29), (-42, 28))
    w.put("mine_portal_timber_adit", 30, 61, 180, level=bench)
    w.put("mining_headframe_hoist_tower", 47, 56, 6, level=bench)
    w.put("seismic_monitoring_vault", -57, 49, 8, level=bench)
    w.put("hydraulic_crawler_excavator", -36, 49, rng.uniform(65, 78))
    w.put("ultra_class_mining_haul_truck", -19, 40, -3)
    w.put("tracked_bulldozer", 4, 51, 123)
    w.put("articulated_haul_truck", 70, -13, -106)
    w.tracks([(-38, 40), (-30, 47), (-21, 49), (1, 47), (24, 40)], 3.4, 1.0, 0.74)

    # Feed hopper, belt, discharge cone and loader arcs share one elevation.
    w.put("aggregate_rock_crusher_plant", -34, -14)
    w.put("radial_aggregate_stacker_conveyor", -13, -14, -4)
    piles = [
        (14, -16, 10, 1.9, 1.6, 204),
        (32, -9, 18, 5.9, 4, 7),
        (45, -12, 14, 4.8, 1, 54),
        (46, -26, 9, 3.4, 0.5, 113),
        (27, -24, 12, 3, 2.6, -38),
    ]
    for i, (x, y, diameter, height, ridge, angle) in enumerate(piles[: 3 + round(2 * density)]):
        w.put(
            "gravel_stockpile_mound",
            x,
            y,
            angle,
            diameter=diameter,
            height=height,
            ridge=ridge,
            loader_bite=int(i in (0, 3)),
            stone_r=0.09 + 0.02 * i,
            stone_g=0.095 + 0.014 * i,
        )
    w.tracks([(14, -18), (14, -29), (9, -36), (-5, -41)], 2.5, 1.1, 0.98)
    w.tracks([(39, -25), (35, -33), (26, -40)], 2.5, 0.92, 0.91)
    w.put("articulated_wheel_loader", 14, -25, 90)
    w.put("dump_truck_tandem", -39, -25, 13)
    w.put("concrete_batching_plant", -45, -56)
    w.put("concrete_mixer_drum_truck", -28, -53, 12)
    w.put("mobile_all_terrain_crane", -51, -12, 92)
    w.put("motor_road_grader", 28, -53, -11)
    w.put("vibratory_asphalt_roller", 40, -55, 171)
    office = w.put("construction_site_trailer", -8, -58)
    gen = w.put("backup_diesel_generator_enclosure", 8, -59, 180)
    route_camp_cables(site, [gen], [office])
    build_perimeter(
        site,
        w.line((-65, -65), (51, -65), (62, -51), (64, -6), (51, 3), (-64, 3)),
        "chain_link",
        gate_width=14 * s,
        gate_state="open",
        barbed_top=True,
    )
    dress(site, Zone(w.box(31, -56, 32, 14)), MotorPool())
    dress(site, Zone(w.box(-16, -28, 21, 12)), ConstructionYard())
    t.analyze()
    return {"bench_rise_m": round(bench - floor, 2), "haul_width_m": 13 * s}


def _failure(w, name, x, y, grade, depth, length, width, level, *, circular=False):
    # Disturbed-ground meshes already incorporate a slope along (0.8, 0.6).
    # Rotate that fall line downhill and cut below the sheet, retaining its lip.
    u, v = w.x - x, w.y - y
    if name == "construction_excavation_trench":
        # The trench runs 63 degrees from model +X, offset toward the spoil.
        along, across = rotate(u, v, math.atan2(0.6, 0.8) + math.radians(27))
        radius = np.maximum(abs(along), abs(across + 0.8) * length / width)
    else:
        radius = np.hypot(u, v) if circular else np.maximum(abs(u) * length / width, abs(v))
    plane = level + w.scale * math.tan(math.radians(grade)) * v
    # Leave at least a DEM cell under the lip. The blast sheet is square
    # around a circular cone, so the supporting grade extends to its corners.
    support = 1.48 * length if name == "impact_blast_crater" else length + 0.6
    collar = 2.35 if name == "impact_blast_crater" else 1.25
    cut = depth * smoothstep(length - collar, length - collar - 1.15, radius)
    bank = 0.12 + 0.04 * np.tanh(w.site.fine)
    w.earth(plane + w.scale * (bank - cut), smoothstep(support + 6, support, radius))
    w.site.cleared |= radius < length + 0.6
    w.put(name, x, y, -90 - math.degrees(math.atan2(0.6, 0.8)), own=True, level=level + 0.01)


def build_disaster_hazard_zone(site: Site, density: float, *, extent=None) -> dict:
    density = resolve_density(density)
    t, rng = site.terrain, site.rng("washout")
    w = _Works(site, t.center, _uphill(t), min(1, min(t.size) / 206, (extent or 90) / 90))
    s = w.scale
    grade = float(np.median(t.dem[(abs(w.x) < 60) & (abs(w.y) < 20)]))
    # Cut the shoulder before the storm. The slide then travels across the
    # uphill lane and the undermined culvert fails below the opposite verge.
    w.earth(grade + s * np.maximum(0, w.y - 2) * 0.3, smoothstep(103, 72, abs(w.x)) * smoothstep(49, 14, abs(w.y)))
    w.apron(-38, -15, 46, 22, grade, gravel=0.59)
    w.apron(50, 10, 36, 13, grade, gravel=0.42)
    route = [(-220, -43), (-100, -13), (-72, -2), (-56, 0), (56, 0), (78, 4), (108, 19), (220, 21)]
    Earthwork.build(site, [w.road(route, 8.4, turning="none")], rain=0.84)

    def at(x):
        return t.elevation(*w.xy(x, 0))

    _failure(w, "landslide_headscarp_slump", -4, 7, 16, 4.1, 10.6, 7.6, at(-4) + 1.6 * s)
    _failure(w, "sinkhole_collapse_pit", 30, -8, 13, 6.2, 9.7, 9.7, at(30) - 1.5 * s, circular=True)
    _failure(w, "impact_blast_crater", 9, -30, 9, 3.4, 9.8, 9.8, t.elevation(*w.xy(9, -30)), circular=True)
    site.scorch(*w.xy(9, -30), 10 * s)
    # Water undercuts the downhill shoulder. A torn lip fans out into
    # tension cracks and a displaced tongue of debris below the road.
    slump = np.hypot((w.x - 28 + 0.39 * (w.y + 14)) / 11, (w.y + 17) / 6) + 0.1 * site.broad
    slip = smoothstep(1.6, 0.38, slump) * smoothstep(-12, -18, w.y)
    t.dem -= s * slip * (1.15 + 0.25 * site.fine)
    site.cleared |= slip > 0.12
    site.wear = np.maximum(site.wear, slip)
    for path in (
        ((19, -4), (16, -8), (17, -11), (14, -15), (15, -18)),
        ((37, -12), (41, -15), (41, -18), (46, -21)),
        ((27, -18), (23, -21), (24, -25), (20, -28), (20, -33)),
    ):
        d, _, _ = polyline_nearest(path, w.x, w.y)
        crack = smoothstep(1.1, 0, d + 0.15 * site.fine)
        t.dem -= 0.42 * s * crack
        site.wear = np.maximum(site.wear, crack)
    for _ in range(18):
        y = rng.uniform(-26, -14)
        x = 31 - 0.52 * (y + 14) + rng.normal(0, 3)
        w.put("broken_concrete_rubble", x, y, rng.uniform(0, 360), size=rng.uniform(0.3, 0.85))
    for offset in (-3, 2, 8):
        site.tread(*w.xy(10 + offset, -30 - 0.6 * offset), s * rng.uniform(4, 9), 0.86, gravel=0.6)
    _failure(w, "construction_excavation_trench", -34, -16, 4, 3.7, 8.9, 5.6, grade - 0.35 * s)
    for _ in range(9 + round(9 * density)):
        x, y = rng.uniform(-11, 3), rng.uniform(-5.3, -3.4)
        site.place(
            "broken_concrete_rubble", *w.xy(x, y), rng.uniform(0, 6.28), over=True, scale=s * rng.uniform(0.28, 0.76), role="debris"
        )
    w.barrier("guard_rail", (-80, -9), (-64, -6), (-56, -6))
    w.barrier(
        "guard_rail",
        (16, -5),
        (43, -5),
        (57, -5),
        (78, -1),
        gaps=[(5 * s, 9 * s, "collapsed"), (9 * s, 23 * s, "missing"), (23 * s, 26 * s, "collapsed")],
        condition=0.53,
    )
    w.barrier("sandbag", (-49, -6), (-44, -8), (-36, -8), (-32, -10), height_m=0.76)
    w.barrier("sandbag", (5, 5), (9, 4), (19, 4), (23, 5), height_m=0.65)
    w.barrier("jersey", (19, -1.5), (24, 2.5), (38, 2.5), (42, -2), color="yellow")

    wreck = w.put("downed_powerline_pole_wreck", 11, -7)
    # The fallen timber runs from the snapped butt to the dropped crossarm.
    poles = [
        site.pole(*w.xy(x, y), 10.5 * s, cables=3, arm_azimuth_deg=math.degrees(w.yaw) + 90, lean_deg=lean)
        for x, y, lean in [(-78, -11, 0), (-48, -10, 2), (-13, -7, 9), (45, -8, 12), (76, -4, 0)]
    ]
    for i in (0, 1, 3):
        site.span("lv", poles[i], poles[i + 1], cables=3, sag_m=1.05 * s)
    for pole, dx, dy, h in [(poles[2], -4.42, 1.5, 0.9), (poles[3], 4.8, -1.5, 0.58)]:
        foot = w.xy(11 + dx, -7 + dy)
        site.span("lv", pole, (*foot, t.elevation(*foot) + h * s), cables=2, sag_m=2.45 * s)
    site.tread(wreck.x, wreck.y, 4 * s, 0.95)
    w.put("hydraulic_crawler_excavator", -21, 0, 11)
    w.put("dump_truck_tandem", -32, 1, 177)
    w.put("articulated_wheel_loader", -22, -10, -125)
    w.put("mobile_all_terrain_crane", -53, -16, -175)
    w.put("portable_light_tower_trailer", -47, -24, 29)
    w.put("motor_road_grader", 48, 2, 177)
    w.put("vibratory_asphalt_roller", 60, 1, -6)
    w.put("seismic_monitoring_vault", 37, 12)
    w.put("roadwork_barricade_cone_zone", -60, 1)
    w.put("roadwork_barricade_cone_zone", 73, 3, 188)
    w.tracks([(-58, -1), (-51, -5), (-42, -6), (-25, -6), (-19, -9), (-19, -16)], 2.4, 0.74, 0.61)
    w.tracks([(94, 12), (73, 3), (65, 3), (60, 7), (53, 10), (45, 8), (42, 3)], 2.2, 0.9, 0.94)
    w.tracks([(-91, -10), (-67, 0), (-52, 2), (-25, 2), (-17, 0)], 2.7, 0.94, 0.88)
    dress(site, Zone(w.box(54, 11, 23, 10)), ConstructionYard())
    t.analyze()
    return {"slide_toe": w.xy(-4, -3), "failed_culvert": w.xy(30, -8), "downed_pole": (wreck.x, wreck.y)}


def _reach(site, extent):
    """Choose a downstream tangent with room for the headpond, tailrace and one industrial bank."""
    t = site.terrain
    x0, y0, x1, y1 = t.bounds
    limit = min(1, (extent or 142) / 142, min(t.size) / 270)
    candidates = []
    for way in t.waterways:
        points = resample(way.points, 7)
        for i in range(1, len(points) - 1):
            a, b = points[max(0, i - 5)], points[min(len(points) - 1, i + 6)]
            dx, dy = b - a
            candidates.append((tuple(points[i]), math.atan2(-dx, dy), way.width))
    # Dry valleys and small survey windows can have no traced reach. Align
    # the impoundment with the fall line through the valley floor there.
    axis = _uphill(t) + math.pi
    dx, dy = rotate(54 * limit, 0, axis)
    candidates.append(((t.center[0] - dx, t.center[1] - dy), axis, 0))
    best = -math.inf
    for (x, y), yaw, width in candidates:
        for side in (1, -1):
            scale = limit
            for u, v in [(-55, -56), (55, -56), (-48, 54), (46, 112), (-16, 112), (side * 151, -89), (side * 151, 91), (side * 55, 100)]:
                dx, dy = rotate(u, v, yaw)
                for delta, low, high in ((dx, x0 - x + 3, x1 - x - 3), (dy, y0 - y + 3, y1 - y - 3)):
                    if abs(delta) > 1e-6:
                        scale = min(scale, (high if delta > 0 else low) / delta)
            score = scale / limit + 0.012 * min(15, width) + (0.42 if width else 0)
            if score > best:
                best = score
                choice = (x, y), yaw, scale, side
    origin, yaw, scale, side = choice
    return _Works(site, origin, yaw, scale), side


def _impound(w):
    """Grade the ogee abutments in the gate model's tailwater datum."""
    site, t = w.site, w.t
    k = 0.64
    x, y, s = w.x / k, w.y / k, w.scale * k
    tail = float(t.elevation(*w.origin)) - 2.8 * s
    # The embedded mesh includes a 12.55 m pool, a crest road at 15.3 m,
    # and a curved sheet of tailwater. Contain the *whole* sheet in the banks.
    bend = 17 * (np.maximum(0, y - 46) / 100) ** 1.7
    radius = abs(x - bend)
    rough = 0.46 * site.broad + 0.15 * site.fine
    bank = 2.55 + rough
    ridge = 15.05 + 0.23 * smoothstep(20, 14, abs(x))
    pool_edge = abs(x) - 26 - 13 * smoothstep(-10, -56, y) + 3 * rough
    upstream = 8.5 + 7.4 * smoothstep(-7, 9, pool_edge)
    crest = lerp(upstream, ridge, smoothstep(-14, -5, y))
    level = lerp(crest, bank, smoothstep(8, 26, y))
    half = lerp(13.2, 10 + 0.026 * y + rough, smoothstep(25, 35, y))
    cut = smoothstep(half + lerp(0.9, 7.5, smoothstep(27, 36, y)), half, radius)
    level = lerp(level, -3.4, cut * smoothstep(-12, -6, y))
    # Riprap in the gate model is seated on an 18 m shoulder and a
    # succession of overlapping 9 m channel cuts. Reproduce that grade
    # through the last stones so their downstream faces stay supported.
    armour = 2.3 + (15.02 - 2.3) * smoothstep(24, 6, abs(y - 1.5))
    for station in range(34, 109, 9):
        centre = 17 * (max(0, station - 46) / 100) ** 1.7
        edge = np.hypot(np.maximum(0, abs(x - centre) - 9.5 - 0.03 * station), np.maximum(0, abs(y - station) - 8))
        armour = lerp(armour, -2.4, smoothstep(7.5, 0, edge))
    bank_strip = smoothstep(22, 18, radius) * smoothstep(12.4, 13.3, radius) * smoothstep(104, 92, y)
    head = smoothstep(-13, -10.5, y) * smoothstep(52, 46, abs(x)) * smoothstep(-3, -6, y)
    level = lerp(level, armour + 0.15, np.maximum(head * smoothstep(12.5, 13.5, abs(x)), bank_strip * smoothstep(0, 7, y)))
    # Taper the impounded water into an inlet and the outlet into the natural channel.
    level = lerp(level, 14.7 + rough, smoothstep(-56, -75, y) * smoothstep(5, 13, abs(x)))
    reach = np.maximum(smoothstep(88, 76, abs(x)) * smoothstep(49, 9, y), smoothstep(65, 32, radius) * smoothstep(187, 168, y))
    influence = reach * smoothstep(-96, -76, y)
    w.earth(tail + s * level, influence)
    site.cleared |= (influence > 0.6) & ((level < 0) | ((y < 0) & (level < 13)) | (abs(y - 3) < 8))
    site.platforms.append(w.box(0, 3, 64, 10))

    # Give the simulation a bed and flow under the model's aerated water.
    # Stop at the sill to avoid a vertical connection through the concrete.
    h = site.hydro
    used = {b.code for b in h.bodies} if h else set()
    code = next(i for i in range(1, 256) if i not in used)
    body = HydroBody(site.issue_id(), code, "river", 0.19)
    if h is None:
        h = HydroContract(np.full(t.dem.shape, np.nan, np.float32), np.zeros(t.dem.shape, np.uint8), [body])
    else:
        h.bodies.append(body)
    replace = (influence > 0.4) & (w.inland > 0.98)
    pool = (y < -1.9) & (level < 12.65)
    outlet = (y > 11) & (level < 0.12)
    wet = replace & (pool | outlet)
    h.surface[replace] = np.nan
    h.body[replace] = 0
    h.surface[wet] = tail + s * np.where(pool[wet], 12.45, -0.11)
    h.body[wet] = code
    if h.flow is None:
        h.flow = np.zeros((*t.dem.shape, 2), dtype=np.float32)
    h.flow[replace] = 0
    h.flow[wet] = np.where(pool[wet, None], 0.16, 1.21) * np.asarray(rotate(0, 1, w.yaw))
    if h.foam is not None:
        h.foam[replace] = 0
        h.foam[wet & outlet] = smoothstep(67, 17, y[wet & outlet])
    site.hydro = t.hydro = h
    return tail


def _spillways(w, tail):
    # Finish after the road cut. The crest bridge includes both approach
    # slabs and the auxiliary chute has a hillside sheet around its channel.
    s = w.scale
    w.put("concrete_spillway_gate_bay", 0, 0, size=0.64, level=tail)
    scale = 0.79
    u, v = (w.x + 25) / scale, (w.y - 17) / scale
    bottom = tail + 1.4 * s
    bed = np.clip((6.5 - v) * 0.33, 0, 5.28)
    channel = smoothstep(4, 2.5, abs(u)) * smoothstep(-14, -10, v) * smoothstep(14, 10, v)
    formation = bed + 0.15 - 1.35 * channel
    reach = smoothstep(19, 14, abs(u)) * smoothstep(22, 16, abs(v))
    w.earth(bottom + s * scale * formation, reach)
    w.put("concrete_spillway_chute", -25, 17, size=scale, level=bottom)


def _powerhouse(w, tail, side):
    site, s = w.site, w.scale
    # +X of the powerhouse follows the penstock. +Y discharges into the river.
    floor = tail + 0.62 * s
    w.apron(30, 45, 29, 36, floor, gravel=0.39, blend=6)
    race = smoothstep(3.0, 1.75, abs(w.y - 45.8)) * smoothstep(27, 25, w.x) * smoothstep(4, 10, w.x)
    w.earth(tail - s, race)
    w.put("small_hydro_penstock_powerhouse", 30, 45, 90, level=floor)
    # A pipe bench along the outer abutment descends to the inlet box
    # at model (-19.5, -1.1), where the built-in riveted penstock starts.
    rack = smoothstep(6, 1, abs(w.x - 33)) * smoothstep(4, 7, w.y) * smoothstep(28, 23, w.y)
    w.earth(tail + s * lerp(9.6, 6.98, smoothstep(5, 24, w.y)), rack)
    w.barrier("pipe", (8, -5), (16, -5), (30, -4), (34, 1), (34, 15), (31.1, 24), diameter_m=1.36 * s, material="zinc", slab=True)
    points = [(32, 62), (14, 76), (-18, 76), (-43, 56)] if side < 0 else [(32, 62), (49, 72), (78, 79), (107, 79)]
    poles = [site.pole(*w.xy(*p), 13 * s, cables=3, arm_azimuth_deg=math.degrees(w.yaw) + 90) for p in points]
    site.span("lv", (*w.xy(31.4, 57.9), floor + 3.1 * s), poles[0], cables=3, sag_m=0.43 * s)
    for a, b in itertools.pairwise(poles):
        site.span("lv", a, b, cables=3, sag_m=0.96 * s)


def build_oilfield_logging_hydro(site: Site, density: float, *, extent=None) -> dict:
    density = resolve_density(density)
    w, side = _reach(site, extent)
    s, t, rng = w.scale, w.t, site.rng("landing")
    tail = _impound(w)
    # Both yards share the valley road. Cut independent benches on the dry bank.
    pad = max(tail + 10 * s, t.elevation(*w.xy(side * 99, -45)))
    landing = max(tail + 3 * s, t.elevation(*w.xy(side * 97, 42)))
    w.apron(side * 100, -44, 86, 78, pad, gravel=0.89)
    w.apron(side * 96, 41, 75, 46, landing, gravel=0.46)
    roads = [
        w.road([(side * 34, 3), (side * 62, 3), (side * 135, 3), (side * 170, 8), (side * 400, 32)], 7),
        w.road([(side * 105, 3), (side * 105, -31)], 6),
        w.road([(side * 84, 3), (side * 84, 31)], 6),
    ]
    Earthwork.build(site, roads, rain=0.45)
    _spillways(w, tail)
    _powerhouse(w, tail, side)

    w.put("oil_drilling_derrick_rig", side * 80, -37)
    w.put("nodding_donkey_pumpjack", side * 69, -65, 6)
    w.put("wellhead_christmas_tree_pad", side * 88, -62)
    w.put("geothermal_wellhead_separator", side * 118, -66)
    w.put("compressor_station_skid", side * 126, -42)
    w.put("gas_flare_stack_boom", side * 130, -18)
    w.put("stacked_lumber_pipe_laydown", side * 116, -22)
    for path in [
        [(69, -65), (69, -73), (88, -73), (88, -62)],
        [(80, -37), (80, -52), (88, -52), (88, -62)],
        [(88, -62), (118, -62), (126, -52), (126, -42)],
        [(126, -42), (136, -42), (136, -18), (130, -18)],
    ]:
        w.barrier("pipe", *((side * x, y) for x, y in path), diameter_m=0.25 * s, material="zinc", valve_m=13, slab=True)
    build_perimeter(site, w.box(side * 100, -44, 82, 74), "chain_link", gate_width=9 * s, gate_state="open", barbed_top=True)

    w.put("sawmill_timber_kiln_shed", side * 114, 45, 180)
    w.put("stacked_lumber_pipe_laydown", side * 69, 30, 8, length=12)
    for x, y, length, height in ((69, 41, 8, 2.1), (70, 44, 5.4, 1.2), (66, 56, 3, 0.65), (93, 55, 6, 1.7)):
        w.put("stacked_cordwood_pile", side * x, y, rng.uniform(-9, 9), length=length, height=height, depth=1.6)
    # At the emptied bay only the two skids and returned pallets remain.
    for x, y in ((72, 54), (76, 53.5)):
        w.put("fallen_nurse_log", side * x, y, 87, size=0.63, length=8, diameter=0.38, moss=0, level=landing + 0.025 * s)
    w.put("stacked_wood_pallets", side * 77, 48, 12, count=3, leaning=0)
    w.put("tracked_bulldozer", side * 115, 25, 9)
    w.put("log_skidder_machine", side * 87, 46, 96)
    w.put("feller_buncher_forestry", side * 121, 68, 61)
    for x, end in [(86, 64), (101, 123), (126, 143)]:
        track = [(side * x, 39), (side * x, 59), (side * (x + end) / 2, 74), (side * end, 88)]
        w.tracks(track, 2.3, 0.79, 0.18)
        for px, py in resample(w.line(*track), 2):
            site.cleared[t.window(px, py, 2.8 * s)] = True
    for _ in range(24 + round(40 * density)):
        x, y = rng.uniform(66, 143) * side, rng.uniform(65, 89)
        px, py = w.xy(x, y)
        if site.cleared[t.window(px, py, 1)].any():
            continue
        name = "slash_brush_pile" if rng.random() < 0.22 else "weathered_tree_stump"
        if site.place(name, px, py, rng.uniform(0, math.tau), scale=s * rng.uniform(0.65, 1.17)):
            site.cleared[t.window(px, py, rng.uniform(2, 4) * s)] = True
            site.tread(px, py, 2.6 * s, 0.46)
    dress(site, Zone(w.box(side * 124, -31, 19, 8)), MotorPool())
    t.analyze()
    return {"dam": w.origin, "tailwater_m": tail, "head_m": 12.55 * 0.64 * s, "industrial_bank": side}


PRESETS: dict[str, dict] = {
    "quarry_mine_site": {
        "builder": build_quarry_mine_site,
        "climate": "montane",
        "purpose": "quarry",
        "ground": GroundCover("granitic", grass=0.45, cured=0.45),
        "ground_biome": "montane_conifer",
        "surround_biome": "montane_conifer",
        "default_size": 260,
        "description": "Benched mine, haul switchback, crushing and concrete yards.",
    },
    "oilfield_logging_hydro": {
        "builder": build_oilfield_logging_hydro,
        "climate": "montane",
        "purpose": "valley_bench",
        "ground": GroundCover("duff", grass=0.65, cured=0.24),
        "ground_biome": "montane_conifer",
        "surround_biome": "montane_conifer",
        "default_size": 300,
        "description": "Oil pad and sawmill above a gated mountain river and powerhouse.",
    },
    "disaster_hazard_zone": {
        "builder": build_disaster_hazard_zone,
        "climate": "montane",
        "purpose": "quarry",
        "ground": GroundCover("granitic", grass=0.45, cured=0.45),
        "ground_biome": "montane_conifer",
        "surround_biome": "montane_conifer",
        "default_size": 240,
        "description": "Mountain washout, collapsed utility line and emergency drainage repairs.",
    },
}
