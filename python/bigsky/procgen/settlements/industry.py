"""Industrial districts laid out from transfer points, process flows and service access."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy import ndimage

from ..dressing import ConstructionYard, Zone, dress
from ..geometry import Box
from ..ground import GroundCover
from ..networks import build_perimeter
from ..rail import FREIGHT, RailYard
from ..site import Anchor, Site


class _Works:
    """A shared construction datum keeps pipe bridges, loading docks and track joints level."""

    def __init__(self, site, density, extent, radius):
        self.site = site
        self.rng = site.rng("works")
        self.density = density
        t = site.terrain
        self.x, self.y = t.center
        self.radius = radius
        reach = min(radius, min(t.size) / 2 - 5, extent or radius)
        x0, _, x1, y1 = t.bounds
        # A refined region may reveal a creek the coarse airfield search missed.
        # Find the largest dry, axis-aligned bench before grading or reserving roads.
        if t.water_distance.min() < 3:
            dry = t.water_distance >= 3
            dry[[0, -1], :] = dry[:, [0, -1]] = False
            room = ndimage.distance_transform_cdt(dry, metric="chessboard") * min(t.dx, t.dy) - 5
            room = np.minimum(room, reach)
            pick = np.argmax(room - 0.01 * np.hypot(t.X - self.x, t.Y - self.y))
            self.x, self.y, reach = (float(a.flat[pick]) for a in (t.X, t.Y, room))
        if reach <= 0:
            raise ValueError("No dry bench for industrial buildings")
        self.scale = reach / radius
        self.west, self.east, self.north = ((x0 - self.x) / self.scale, (x1 - self.x) / self.scale, (y1 - self.y) / self.scale)
        site.camp_center = self.x, self.y

    def xy(self, x, y):
        return self.x + x * self.scale, self.y + y * self.scale

    def box(self, x, y, width, depth):
        return Box(*self.xy(x, y), width * self.scale / 2, depth * self.scale / 2)

    def grade(self, x, y, width, depth):
        t = self.site.terrain
        pad = self.box(x, y, width, depth)
        t.grade(pad, 13, 0)
        self.site.platforms.append(pad)
        t.analyze()

    def apron(self, x, y, width, depth, stone=0.76):
        self.site.spread(self.box(x, y, width, depth), 2.6, gravel=stone, wear=0.84, clear=0.75)

    def fence(self, x, y, width, depth, *gates):
        build_perimeter(
            self.site,
            self.box(x, y, width, depth),
            "chain_link",
            gate_state="open",
            gates=[(*self.xy(*point[:2]), point[2] * self.scale) if len(point) == 3 else self.xy(*point) for point in gates],
            gate_width=8 * self.scale,
            barbed_top=True,
            condition=0.86,
        )

    def road(self, *points, width=7, gravel=False):
        road = self.site.add_road(
            [self.xy(*p) for p in points],
            width * self.scale,
            "gravel_road" if gravel else "asphalt_weathered",
            surface="ground" if gravel else "draped",
        )
        road.update(curb="no", sidewalk="none", has_centerline=width >= 8 and not gravel)

    def put(self, name, x, y, angle=0, *, role="", age=None, **params):
        copies = 3 if name in {"palletized_freight_yard_stack", "flatbed_freight_truck", "aeration_treatment_basin"} else 1
        v = self.site.pool.draw(name, self.site.rng("equipment", x, y), size=copies)
        if params:
            v = replace(v, params={**v.params, **params})
        if age is not None:
            v = replace(v, env={"age": age, "weathering": age})
        p = self.site.place(name, *self.xy(x, y), math.radians(angle), variant=v, role=role, scale=self.scale, gap=0.15 * self.scale)
        if p:
            p.pad = False
            self.site.spread(p.box, 1.6, gravel=0.55, wear=0.8, clear=0.55)
        return p

    def pipe(self, *points, material="zinc"):
        line = [self.xy(*p) for p in points]
        self.site.linear("pipe", line, diameter_m=0.32 * self.scale, material=material, valve_m=18, slab=True)
        self.site.path(line, 1.3, 0.69, gravel=0.61)

    def racks(self, x, y, bays):
        for i in range(bays):
            # The measured footprint includes 5 cm of fittings at each end.
            v = self.site.pool.variants("pipe_rack_bridge_segment")[0]
            p = self.site.place(v.asset, *self.xy(x + 9 + 18 * i, y), variant=v, scale=self.scale, over=True)
            p.pad = False
            self.site.solids.add(p.box)
            self.site.spread(p.box, 1.2, gravel=0.7, wear=0.65, clear=0.4)

    def rail(self, x, end, electric=False, through=False):
        return RailYard(
            self.site,
            self.x + x * self.scale,
            self.y - end * self.scale,
            self.y + end * self.scale,
            electric=electric,
            scale=self.scale,
            through=through,
        )

    def finish(self):
        self.site.terrain.analyze()
        return {
            "extent_m": round(self.radius * self.scale, 2),
            "roads": len(self.site.roads),
            "railcars": sum(p.role == "rolling_stock" for p in self.site.placements),
            "pipes": sum(line.kind == "pipe" for line in self.site.linears),
        }


def build_rail_freight_yard(site: Site, density: float, *, extent=None) -> dict:
    w = _Works(site, density, extent, 140)
    w.road((w.west, -107), (73, -107), (80, -104), (83, -97), (83, w.north), width=8.1)
    site.cleared |= site.road_distance < 6
    w.road((-117, -107), (-117, 96), (-112, 101), (30, 101), (35, 96), (35, -12), (31, -18), (1, -27), (-4, -35), (-4, -107), width=8)
    w.road((-117, -12), (35, -12))
    w.road((-44, -12), (-44, 101), width=6, gravel=True)
    w.grade(-4, 0, 246, 270)
    receiving = w.rail(58, 133, through=True)
    receiving.consist(0, FREIGHT, position=w.rng.uniform(0.18, 0.6))
    receiving.consist(1, ("rail_maintenance_tamper",), position=0.18, reverse=True)
    receiving.consist(1, ("double_stack_intermodal_wellcar",) * (2 + round(2 * density)), position=0.08)
    receiving.consist(2, ("open_coal_gondola_car",) * 2, position=0.36)
    receiving.consist(3, ("rail_boxcar_50ft",) * 3, position=0.98)
    electric = w.rail(105, 133, True, through=True)
    electric.consist(0, ("high_speed_passenger_train_car", "commuter_rail_coach", "commuter_rail_coach"), position=0.6)
    electric.consist(1, ("commuter_rail_coach",) * 3, reverse=True, position=0.63)

    # Back the loading annexes against the north walls. Leave a full trailer length to pull out.
    w.apron(-39, -60, 148, 86)
    w.put("industrial_warehouse_silo", -96, -79, height=7.4, silos=2, age=0.73)
    w.put("loading_dock_leveler_bay", -96, -64.35, open_bay=2)
    w.put("semi_tractor_trailer_53ft", -95, -51.4, 90, paint_preset="navy")
    w.put("steel_mill_gantry_bay", -47, -85, 180, age=0.92, bridge_position=-0.44)
    w.put("loading_dock_leveler_bay", -47, -71, open_bay=1, wall_r=0.16)
    w.put(
        "industrial_warehouse_silo",
        23,
        -69,
        -90,
        height=12,
        depth=20,
        width=32,
        docks=3,
        silos=0,
        roof_vents=0,
        cladding="tiltup_concrete",
        age=0.18,
    )
    w.apron(35, -71, 9, 39, 0.47)
    for x, y in ((-79, -63), (-79, -56), (-72, -62), (-55, -63), (-31, -56), (-30, -49), (20, -40)):
        w.put("palletized_freight_yard_stack", x, y, w.rng.uniform(-7, 7))
    w.put("industrial_warehouse_forklift", -87, -46, 132, fleet_number="25")
    w.put("industrial_warehouse_forklift", -49, -60, -85, fleet_number="37")
    for x, stop in ((-95, -62), (-47, -68)):
        for lane in (-1, 1):
            site.path([w.xy(x + lane + off, y) for off, y in ((0, stop), (0, -42), (3, -26), (10, -14))], 1.1, 1, gravel=0.98)
    w.put("flatbed_freight_truck", -66, -28, 4)
    w.put("fuel_tanker_semi_truck", 10, -45, -90)
    w.apron(-79, 42, 59, 89, 0.55)
    w.put("steel_building_frame_wip", -78, 53)
    w.put("tower_crane_construction", -95, 26)
    w.put("tubular_facade_scaffolding", -78, 67)
    w.put("telescopic_forklift_telehandler", -57, 38, 112)
    w.put("scissor_aerial_lift", -61, 51, 90)
    w.put("construction_site_trailer", -91, 80, 180)
    w.put("self_supporting_lattice_telecom", -59, 80)
    w.put("roll_off_construction_dumpster", -86, 94)
    w.put("stacked_cable_reel_spools", -104, 72)
    w.put("propane_cage_exchange_rack", -106, -62, 90, role="forklift_fuel")
    w.put("commercial_front_load_dumpster", -17, -61, role="refuse")
    dress(site, Zone(w.box(-75, 15, 42, 29), entrance=w.xy(-75, -8)), ConstructionYard())

    # Transfer apron along the receiving line, with rows broken by forklift aisles.
    w.apron(-2, 41, 64, 91)
    for row in range(2 + round(2 * density)):
        y = 8 + row * 23
        if row % 3 != 1:
            w.put("flatbed_freight_truck", (10, -12, -22, 2)[row], y + 9, 180 * (row == 0) + w.rng.uniform(-7, 7))
        if row != 2:
            w.put("industrial_warehouse_forklift", 21, y + row, w.rng.uniform(-80, 30))
        for col in w.rng.choice(6, size=(4, 2, 5, 3)[row], replace=False):
            w.put("palletized_freight_yard_stack", -27 + 8 * col, y + w.rng.uniform(-1.4, 1.4), w.rng.uniform(-9, 9))
    # Keep the loading tracks and apron inside one fence with the receiving line.
    w.fence(-26, 0, 202, 233, (57, 116.5, 22), (58, -116.5, 12))
    site.path([w.xy(35, 42), w.xy(40, 42)], 5, 0.95, gravel=0.84)
    return w.finish()


def _substation(w, x, y):
    w.apron(x, y, 64, 40, 0.95)
    for dy in (-10, 6):
        w.put("substation_breaker_bay", x - 19, y + dy)
        w.put("substation_power_transformer", x - 4, y + dy)
        w.put("utility_battery_bess_container", x + 15, y + dy)
        w.site.linear("ground_cable", [w.xy(x + off, y + dy) for off in (-13, -5, 5)], cables=3)
    w.fence(x, y, 67, 43, (x, y - 21.5))
    w.site.path([w.xy(x, y - 33), w.xy(x, y - 13)], 4, 0.86, gravel=0.78)


def _solar(w, x, y, columns):
    # The single-axis table rotates about east-west. Project sunlight onto its normal plane.
    sky = w.site.atmosphere_spec
    tilt = -25
    if sky:
        north = math.sin(math.radians(sky.sun_azimuth_deg))
        tilt = round(max(-42, min(42, math.degrees(math.atan2(north, math.tan(math.radians(sky.sun_elevation_deg)))))))
    rows = 5 + round(5 * w.density)
    for i in range(columns):
        for j in range(rows):
            w.put("ground_mount_solar_tracker", x + 21 * i, y + 5 * j, tilt_deg=tilt)
    for i in range(columns):
        w.site.path([w.xy(x + 21 * i - 10, y - 2), w.xy(x + 21 * i - 10, y + 5 * rows)], 2, 0.78, gravel=0.45)


def _transmission(w, y):
    """Join the twin bundle tails authored by both plugins, including their initial sag."""
    s = w.scale
    tower = w.put("lattice_deadend_tower", 0, y, line_angle_deg=0, span_m=12)
    for side in (-1, 1):
        pole = w.put("steel_monopole_transmission", side * 133, y, span_m=40)
        if not pole or not tower:
            continue

        def anchor(p, dx, dy, dz):
            return Anchor(p.x + dx * s, p.y + dy * s, w.site.terrain.elevation(p.x, p.y) + dz * s)

        def tie(a, b, radius=0.0152, pole=pole):
            w.site.span("hv", anchor(tower, *a), anchor(pole, *b), cables=1, sag_m=2.2 * s, cable_radius_m=radius * s)

        # Heights of the strain lugs and of the davit pins above the two foundations.
        for sign in (-1, 1):
            for z, reach, tier, arm in ((19.2, 6.5, 0.645, 3.35), (24.3, 7.4, 0.775, 3.95), (29.4, 5.7, 0.905, 3.05)):
                pin = 32 * tier + sign * 0.28
                tip = 0.66 - 0.47 * (pin - 0.62) / 31.38 + 0.02 + arm
                drop = 0.1  # pin is set back from the rounded davit tip
                clamp = 3.53 / math.hypot(1, 0.15)
                for offset in (-0.2285, 0.2285):
                    tie(
                        (side * (12 + 0.72 + clamp), sign * reach + offset, z + 0.03 - 0.15 * (clamp + 6)),
                        (-side * 40, sign * (tip - drop) + offset, pin + 0.3 * arm - 0.006 - 0.145 - 3.132 - 2.6),
                    )
            tie((side * 12.618, sign * 3.4, 33.355), (-side * 40, 0.85, 30.56), 0.0078)


def build_refinery_power_complex(site: Site, density: float, *, extent=None) -> dict:
    w = _Works(site, density, extent, 154)
    w.road((w.west, -119), (w.east, -119), width=8.1)
    w.road((-92, -119), (-92, 113), (-86, 119), (123, 119), (129, 113), (129, -119), width=8)
    w.road((-92, 10), (129, 10))
    w.road((39, 10), (39, 119), width=6, gravel=True)
    w.grade(0, 0, 286, 300)
    spur = w.rail(-117, 146)
    spur.consist(0, ("rail_tank_car_dot111",) * 5, position=0.95)
    spur.consist(1, ("open_coal_gondola_car",) * 4, position=0.17)
    w.apron(-104, 25, 10, 176)
    w.put("coal_ash_conveyor_gallery", -101, 62, 90)
    w.put("steel_mill_gantry_bay", -68, -37, 90)
    w.put("fuel_tanker_semi_truck", -72, -77, -90)
    w.apron(-3, -53, 162, 108)
    for x in (-47, -28, -9, 10):
        w.put("refinery_distillation_column", x, -31, height=w.rng.uniform(24, 36))
        w.pipe((x, -31), (x, -46))
        w.put("chemical_tank_farm_bund", x, -66)
        w.pipe((x, -66), (x, -46), material="rust")
    w.racks(-58, -46, 5)
    w.pipe((-68, -37), (-68, -46), (-58, -46))
    for y in (-23, -70):
        for x in (55, 98):
            w.put(
                "floating_roof_oil_tank", x, y, fill=round(w.rng.uniform(0.26, 0.92), 2), tank_id=f"T-{201 + (x == 98) + 2 * (y == -70)}"
            )
            w.pipe((x, y), (x, -46))
    w.pipe((32, -46), (55, -46), (98, -46))
    for x, tank in zip((-43, -22, -1, 20), (-47, -28, -9, 10), strict=True):
        w.put("spherical_lpg_hortonsphere", x, -94)
        w.pipe((x, -94), (x, -83), (tank, -83), (tank, -66))
    w.apron(-25, 65, 121, 95)
    w.put("combined_cycle_turbine_hall", -62, 42)
    w.put("industrial_smokestack_chimney", -69, 78)
    w.put("hyperbolic_cooling_tower", 10, 80)
    w.pipe((-62, 42), (-62, 62), (5, 62), (5, 80))
    w.pipe((-62, 44), (-62, 64), (2, 64), (2, 80), material="blue")
    _substation(w, 83, 41)
    _solar(w, 60, 75, 3)
    _transmission(w, -134)
    w.fence(18, 0, 214, 221, (-89, -77), (125, -46))
    return w.finish()


def build_water_treatment_works(site: Site, density: float, *, extent=None) -> dict:
    w = _Works(site, density, extent, 122)
    w.road((w.west, -88), (w.east, -88), width=8)
    w.road((-98, -88), (-98, 83), (-92, 89), (92, 89), (98, 83), (98, -88))
    w.road((-98, -21), (98, -21), width=6)
    w.grade(0, 0, 220, 205)
    w.apron(-39, 31, 95, 94, 0.51)
    w.apron(57, 31, 65, 94, 0.66)
    # Keep the service aisle open along the transfer main between process trains.
    w.apron(17, 31, 17, 94, 0.44)
    site.path([w.xy(17, -21), w.xy(17, 89)], 4, 0.94, gravel=0.85)
    # Parallel aeration lanes discharge through a common pipe gallery to the settling train.
    w.racks(-81, 32, 5)
    for x in (-67, -29):
        for y in (2, 18, 48, 64):
            w.put("aeration_treatment_basin", x, y)
            w.pipe((x + 10, y), (x + 19, y), material="blue")
        w.pipe((x + 19, 2), (x + 19, 64), material="blue")
    for y in (1, 31, 61):
        for x in (39, 72):
            w.put("circular_clarifier_basin", x, y, bridge_azimuth=round(w.rng.uniform(0, 360)))
            w.pipe((x, y), (x, y + 12), (55, y + 12))
    w.pipe((55, 13), (55, 73), material="blue")
    w.pipe((9, 32), (18, 32), (18, 43), (39, 43))
    w.put("chemical_tank_farm_bund", 1, 1)
    w.pipe((1, 1), (1, 32))
    w.apron(-54, -54, 77, 49)
    for x in (-73, -39):
        for y in (-65, -42):
            w.put("anaerobic_digester_dome", x, y)
            w.pipe((x, y), (-55, y))
    w.pipe((-55, -42), (-55, -65), material="rust")
    _substation(w, 57, -55)
    _solar(w, -10, -76, 2)
    w.fence(0, 0, 211, 190)
    return w.finish()


PRESETS: dict[str, dict] = {
    "rail_freight_yard": {
        "builder": build_rail_freight_yard,
        "climate": "temperate",
        "purpose": "airfield",
        "ground": GroundCover("granitic", grass=0.54, cured=0.55, relief=0.07),
        "ground_biome": "camp_earth",
        "surround_biome": "temperate_broadleaf",
        "default_size": 320,
        "description": "Intermodal yard, electrified passenger line and warehouse expansion.",
    },
    "refinery_power_complex": {
        "builder": build_refinery_power_complex,
        "climate": "temperate",
        "purpose": "airfield",
        "ground": GroundCover("clay", grass=0.43, cured=0.7, relief=0.06),
        "ground_biome": "camp_earth",
        "surround_biome": "temperate_broadleaf",
        "default_size": 340,
        "description": "Oil storage, process trains, rail unloading, generation and transmission.",
    },
    "water_treatment_works": {
        "builder": build_water_treatment_works,
        "climate": "temperate",
        "purpose": "airfield",
        "ground": GroundCover("loam", grass=0.76, cured=0.32, relief=0.05),
        "ground_biome": "camp_earth",
        "surround_biome": "temperate_broadleaf",
        "default_size": 280,
        "description": "Municipal aeration, clarification and digestion with on-site solar storage.",
    },
}
