"""Civil gates and hardened dispersal stands on a common airside pavement plan."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from .. import networks
from ..geometry import beyond, rotate, smoothstep
from ..ground import GroundCover
from ..site import Site
from .fob import QUARTER, _Compound


class _Airfield(_Compound):
    def pave(self, line, width, material="asphalt_weathered", *, runway=False, tint=1):
        # Earthwork has already levelled the entire flight line. Benching each
        # strip independently would put a crown and ditches across the apron.
        self.site.roads.append(
            {
                "instance_id": self.site.issue_id(),
                "points_xy": [list(self.xy(x, y)) for x, y in line],
                "width_m": width,
                "material": material,
                "surface": "draped",
                "has_centerline": runway,
                "road_class": "primary" if runway else "service",
                "curb": "no",
                "road_tint": [tint] * 3,
            }
        )

    def stand(self, name, u, v, yaw=0, role="aircraft", **options):
        if role == "aircraft":
            options["params"] = {"apron": 0}
        p = self.put(name, u, v, yaw, role, **options)
        if p:
            p.lift = 0.018  # local pavement above grade
        return p

    def flight_line(self, military, density):
        h = self.h
        gate = self.access(0.74 * h, -0.76 * h, min(7, 0.1 * h), paved=True)
        t = self.site.terrain
        u, v = rotate(t.X - self.x, t.Y - self.y, -self.yaw)
        rw, taxi = -0.72 * h, -0.32 * h
        radius = (taxi - rw) / 2
        width = min(42, 0.27 * h)
        low, high = round(float(v.min()), 5), round(float(v.max()), 5)
        pad = min(26, 0.16 * h)
        # Leave the approaches open. Return the east fence along the taxi strip
        # and close the radar compound separately on the secure side.
        kind = "hesco" if military else "chain_link"
        style = {"razor_wire": True, "gate_state": "open"}
        if military:
            style["courses"] = 2
        points = [self.xy(x, y) for x, y in ((-0.12 * h, -h), (h, -h), (h, h), (-0.12 * h, h))]
        gate_at = math.dist(points[0], gate)
        self.site.linear(kind, points, gaps=[(gate_at - 4.5, gate_at + 4.5, "gate")], **style)
        self.site.linear(kind, [self.xy(-h, low), self.xy(-h, high)], **style)
        radar = self.box(0.855 * h, 0.55 * h, 0.23 * h, 0.22 * h)
        networks.build_perimeter(self.site, radar, kind, gates=[self.xy(0.855 * h, 0.44 * h)], open_roads=False, **style)

        # Mow the safety shoulders and ease the flight line into the surveyed
        # elevations at the two ends. The taxi loop shares the same formation.
        strip = self.box((taxi + rw) / 2, (low + high) / 2, taxi - rw + width + 10, high - low)
        self.site.platforms.append(strip)
        distance = beyond(strip, t.X, t.Y)
        shoulder = np.clip(17 + 10 * self.site.broad + 3 * self.site.fine, 5, 38)
        self.site.cleared |= (distance < shoulder) | (beyond(self.wall, t.X, t.Y) < shoulder)
        # Thin the scrub in patches where the detailed vegetation gives way
        # to the regional ground cover beyond the survey.
        rim = np.minimum.reduce((t.X - t.bounds[0], t.Y - t.bounds[1], t.bounds[2] - t.X, t.bounds[3] - t.Y))
        self.site.cleared |= rim < np.clip(9 + 12 * self.site.broad + 3 * self.site.fine, 0, 38)
        run = np.minimum(v - low, high - v)
        level = t.elevation(self.x, self.y)
        t.dem += (level - t.dem) * smoothstep(25, 0, distance) * smoothstep(0, min(55, 0.27 * h), run) * t.inland()
        if self.site.region:
            for layer in self.site.region.levels:
                if layer.tree_density is not None:
                    a = np.linspace(-layer.half_extent_m, layer.half_extent_m, len(layer.dem))
                    lateral, along = rotate(a[None, :] - self.x, -a[:, None] - self.y, -self.yaw)
                    layer.tree_density *= 1 - smoothstep(width + 35, width, abs(lateral - rw)) * smoothstep(850, 440, abs(along))
        end = min(-low, high) - pad
        # Keep the runway and through taxi lane clear even on short survey windows.
        for centre, span in ((rw, width), (taxi, width / 2)):
            self.site.solids.add(self.box(centre, 0, span, 2 * end))
        # Flush, alternating strips of asphalt and edge paint at each threshold.
        # Separate the pours here to avoid coplanar faces over the runway mesh.
        threshold = min(18, end * 0.14)
        self.pave([(rw, -end + threshold), (rw, end - threshold)], width, runway=True)
        for side, edge in ((-1, low), (1, high)):
            # Leave a two-metre unpaved safety lip so country roads only join the access gate.
            self.pave([(rw, side * end), (rw, edge - 2 * side)], width, tint=0.68)
            for i in range(-12, 13):
                material = "edge_paint" if abs(i) % 2 and abs(i) < 11 else "asphalt_weathered"
                u = rw + i * width / 25
                self.pave([(u, side * (end - threshold)), (u, side * end)], width / 25, material)
        loop = []
        for side in (-1, 1):
            for a in np.linspace(0, math.pi, 21):
                loop.append((rw + radius + side * radius * math.cos(a), side * (end - radius * (1.6 - math.sin(a)))))
            # Paired threshold lights stand outboard of the blast pad.
            for hand in (-1, 1):
                self.site.place(
                    "runway_approach_light_bar",
                    *self.xy(rw + hand * (width / 2 + 8), side * (end + 4)),
                    self.yaw,
                    role="threshold",
                    over=True,
                )
        self.pave(loop, width * 0.5, tint=1.18)
        self.put("windsock_mast_assembly", -0.51 * h, 0.42 * h, role="weather")
        self.put("automated_weather_station_asos", -0.52 * h, -0.39 * h, role="weather")
        # Alternate concrete pours at the stands, leaving grass islands between the three taxiway links.
        self.left, self.right = -0.18 * h, 0.53 * h
        self.front = 0.83 * h
        for y in (-0.5 * h, 0, 0.5 * h):
            self.pave([(taxi + width / 4, y), (self.left, y)], 0.13 * h)
        for a, b in pairwise(np.linspace(-self.front, self.front, 7)):
            left = 0.33 * h if military and b > 0.8 * h else self.left
            self.pave(
                [(left, (a + b) / 2), (self.right, (a + b) / 2)],
                b - a,
                "weathered_concrete",
                tint=float(self.site.rng("concrete", a).uniform(0.72, 0.91)),
            )
        self.put("airport_control_tower", 0.71 * h, -0.25 * h, QUARTER, "tower")
        self.put("airport_radar_radome_tower", 0.86 * h, 0.55 * h, role="radar")
        for v in (-0.75, -0.13, 0.86):
            self.put("high_mast_interchange_light", self.right + 3, v * h, role="light")
        self.put(
            "aircraft_steel_hangar",
            0.67 * h,
            -0.56 * h,
            QUARTER,
            "hangar",
            params={"label": "HANGAR 2" if military else "HANGAR 7", "door_open": 0.4 + 0.54 * density},
        )
        self.pave([(self.right, -0.56 * h), (0.67 * h, -0.56 * h)], 0.24 * h, "weathered_concrete")
        self.pave([(0.49 * h, -0.8 * h), (0.9 * h, -0.8 * h)], max(10, 0.12 * h))
        rng = self.site.rng("parking")
        for i in range(round(3 + 10 * density)):
            u = 0.74 * h + (-1 if i % 2 else 1) * (6.5 + 3.45 * (i // 2))
            if not 0.5 * h + 1 < u < 0.9 * h - 1:
                continue
            self.stand(
                str(rng.choice(["compact_hatchback_car", "luxury_sedan_car", "suburban_vehicle"])),
                u,
                -0.8 * h + min(4, 0.03 * h),
                QUARTER + rng.normal(0, 0.05),
                "parking",
            )


def build_civil_airfield(site: Site, density: float, *, extent=None) -> dict:
    field = _Airfield(site, extent, 180)
    field.flight_line(False, density)
    h = field.h
    field.put("vor_dme_navigation_beacon", -0.52 * h, 0.04 * h, role="navigation")
    field.put("doppler_weather_radar_dome", 0.77 * h, 0.81 * h, role="weather")
    # Leave room for the entire swept wing and jetway on the hardstand.
    # A smaller field serves general aviation from the same access road.
    if field.right - field.left < 86:
        field.put("commercial_modular", 0.74 * h, 0.38 * h, -QUARTER, "terminal", params={"stories": 1})
        field.stand("single_engine_cessna_plane", 0.17 * h, 0.27 * h, -QUARTER)
        field.stand("twin_engine_prop_aircraft", 0.17 * h, -0.39 * h, -QUARTER + 0.08)
        if density >= 0.35:
            field.stand("business_jet_aircraft", 0.17 * h, -0.07 * h, -QUARTER)
        if density >= 0.7:
            field.stand("regional_turboprop_aircraft", 0.17 * h, 0.61 * h, -QUARTER)
        field.stand("aviation_fuel_bowser_truck", 0.43 * h, 0.18 * h, QUARTER, "fuel")
        return field.summary("civil_airfield", density)
    # The terminal runs along the landside edge of the two passenger stands.
    for i in range(5):
        field.put(
            "commercial_modular",
            field.right + 8.5,
            0.34 * h + (i - 2) * 19,
            -QUARTER,
            "terminal",
            params={"stories": 2 + (i == 2), "solar": i % 2, "hvac_count": 1 + i % 3},
        )
    for name, station, nose, door, floor in (
        ("widebody_airliner_jet", 0.5, 31.5, 7.6, 4.9),
        ("narrowbody_airliner_jet", 0.04, 18.8, 4.7, 3.55),
    ):
        v = station * h
        u = field.right - 29 + door - nose
        plane = field.stand(name, u, v, -QUARTER)
        if not plane:
            continue
        # The bridge and belt approach opposite sides of the forward cabin,
        # inside the wingspan but clear of both the wing root and engine.
        x = u + nose - door
        field.stand(
            "passenger_jetway_boarding_bridge",
            x + 15,
            v + 9.6,
            math.pi + 0.4,
            "gate",
            over=True,
            params={"length": 30, "cab_angle": 55, "cab_floor": floor, "gate": "A2" if station > 0.1 else "A1"},
        )
        field.stand("baggage_belt_loader_cart", x, v - 9, QUARTER, "baggage", over=True)
        field.stand("aircraft_pushback_tug", u + nose + 5, v, 0, "tug")
        field.stand("aviation_fuel_bowser_truck", u + nose + 5, v - 15, QUARTER + 0.15, "fuel")
    field.stand("heavy_cargo_freighter_jet", 0.09 * h, -0.57 * h, -QUARTER)
    field.stand("regional_turboprop_aircraft", 0.33 * h, -0.26 * h, -QUARTER + 0.12)
    field.stand("business_jet_aircraft", -0.03 * h, -0.206 * h, -QUARTER - 0.15)
    field.stand("single_engine_cessna_plane", 0.38 * h, -0.67 * h, -0.85)
    if density >= 0.35:
        field.stand("twin_engine_prop_aircraft", 0.4 * h, -0.55 * h, -1.2)
    if density >= 0.7:
        field.stand("business_jet_aircraft", -0.06 * h, 0.05 * h, -QUARTER + 0.22)
    field.stand("aircraft_pushback_tug", 0.31 * h, -0.49 * h, 0.22, "tug")
    field.stand("aviation_fuel_bowser_truck", 0.1 * h, -0.78 * h, 0.2, "fuel")
    return field.summary("civil_airfield", density)


def build_military_airbase(site: Site, density: float, *, extent=None) -> dict:
    field = _Airfield(site, extent, 175)
    field.flight_line(True, density)
    h = field.h
    for i in (-1, 1):
        for j in (-1, 1):
            field.put("perimeter_security_watchtower", i * (h - 9), j * (h - 9), math.atan2(j, i) - QUARTER, "watch")
    field.put("jersey_concrete_barrier_row", 0.74 * h - 13, -h + 9, 0.15, "guard")
    field.put("commercial_modular", 0.84 * h, -0.07 * h, QUARTER, "operations", params={"storefront": 0})
    field.put("guyed_broadcast_mast", 0.12 * h, 0.845 * h, role="signals")
    field.put("phased_array_radar_facility", 0.71 * h, 0.77 * h, QUARTER, "radar")
    field.put("parabolic_satcom_dish_large", 0.9 * h, 0.68 * h, role="signals")
    rng = site.rng("squadron")
    for i in range(1 + round(4 * density)):
        v = 0.084 * h + 37 * i
        if v > 0.74 * h:
            break
        if field.put(
            "hardened_aircraft_shelter",
            field.right + 17,
            v,
            QUARTER,
            "shelter",
            params={"shelter_number": i + 1, "door_open": round(rng.uniform(0.1, 1), 2)},
        ):
            field.stand("fighter_jet_aircraft", field.right - 12, v, QUARTER + rng.normal(0, 0.05))
            field.stand("aircraft_pushback_tug", field.right - 17, v - 10, rng.uniform(-0.6, 0.6), "tug")
    if h > 72:
        field.stand("military_transport_turboprop", 0.11 * h, -0.5 * h, -QUARTER)
    else:
        field.stand("fighter_jet_aircraft", 0.16 * h, -0.49 * h, QUARTER)
    field.stand("aviation_fuel_bowser_truck", 0.27 * h, -0.42 * h, QUARTER + 0.3, "fuel")
    if density >= 0.35:
        field.stand("attack_helicopter", 0.02 * h, -0.19 * h, 0.58)
    if h > 72 or density >= 0.7:
        field.stand("male_recon_uav_drone", 0.02 * h, 0.23 * h, QUARTER)
    if h > 72 and density >= 0.7:
        field.stand("fighter_jet_aircraft", 0.02 * h, 0, QUARTER + 0.14)
    field.stand("radiometric_tarp_calibration_pad", 0.02 * h, 0.5 * h, role="calibration")
    field.stand("aerial_photogrammetry_gcp_target", 0.11 * h, 0.55 * h, role="calibration")
    for i, name in enumerate(("main_battle_tank", "wheeled_apc_carrier", "tactical_utility_4x4")):
        field.stand(name, 0.43 * h - i * 7, -0.71 * h, -QUARTER + rng.normal(0, 0.13), "security")
    # Screen the vehicle staging bays from the apron and protect the signals compound.
    field.put("concrete_t_wall_blast_barrier", 0.4 * h, -0.63 * h, role="blast")
    field.put("hesco_bastion_barrier_wall", 0.64 * h, -0.91 * h, role="blast")
    field.put("chain_link_razor_fence_section", 0.84 * h, 0.84 * h, role="security")
    return field.summary("military_airbase", density)


PRESETS: dict[str, dict] = {
    "civil_airfield": {
        "builder": build_civil_airfield,
        "climate": "temperate",
        "purpose": "airfield",
        "ground": GroundCover("loam", grass=0.78, cured=0.37),
        "ground_biome": "temperate_broadleaf",
        "surround_biome": "temperate_broadleaf",
        "default_size": 560,
        "description": "Runway threshold, taxi loop, passenger gates, cargo stands and general aviation apron.",
    },
    "military_airbase": {
        "builder": build_military_airbase,
        "climate": "arid",
        "purpose": "airfield",
        "ground": GroundCover("sand", grass=0.22, cured=0.92),
        "ground_biome": "arid_chaparral",
        "surround_biome": "arid_chaparral",
        "default_size": 520,
        "description": "Guarded flight line with hardened shelters, an airlift ramp and a radar station.",
    },
}
