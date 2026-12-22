"""A secured forward base on a cut-and-fill bench."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy import ndimage

from .. import dressing, networks
from ..earthwork import Earthwork
from ..facades import facade_params
from ..geometry import Box, beyond, rotate, smooth_line, smoothstep
from ..ground import GroundCover
from ..site import Site

QUARTER = math.pi / 2


class _Compound:
    """Survey a dry square, orient its east side downwind and build in local metres."""

    def __init__(self, site, extent, limit):
        t = site.terrain
        self.site = site
        self.first = len(site.placements)
        self.yaw = round(site.rng("wind").uniform(0, 4)) % 4 * QUARTER
        # Chebyshev distance gives the inscribed square, including its corners.
        dry = ndimage.distance_transform_cdt(np.pad(t.water_distance > 3, 1))[1:-1, 1:-1]
        space = dry * min(t.dx, t.dy) - 5
        radius = np.minimum(space, min(extent or 0.4 * min(t.size), limit))
        cx, cy = t.center
        score = radius - 0.06 * np.hypot(t.X - cx, t.Y - cy) - 0.05 * t.slope
        k = np.unravel_index(np.argmax(score), score.shape)
        self.h = float(radius[k])
        if self.h < 14:
            raise ValueError("The compound needs a wider dry bench")
        self.x, self.y = site.camp_center = float(t.X[k]), float(t.Y[k])
        self.wall = self.box(0, 0, 2 * self.h, 2 * self.h)
        pad = self.wall._replace(hx=self.h + 1, hy=self.h + 1)
        t.grade(pad, max(4, self.h * 0.09), 0.0)
        site.platforms.append(pad)
        site.cleared |= (abs(t.X - self.x) <= self.h + 2) & (abs(t.Y - self.y) <= self.h + 2)

    def xy(self, u, v):
        dx, dy = rotate(u, v, self.yaw)
        return self.x + dx, self.y + dy

    def box(self, u, v, w, d):
        return Box(*self.xy(u, v), w / 2, d / 2, math.cos(self.yaw), math.sin(self.yaw))

    def access(self, u, end, width, paved=False):
        t = self.site.terrain
        gate = self.xy(u, -self.h)
        direction = rotate(0, -1, self.yaw)
        axis = int(abs(direction[1]) > 0.5)
        edge = t.bounds[axis + (2 if direction[axis] > 0 else 0)]
        reach = abs(gate[axis] - edge)
        bend = min(0.25 * reach, 0.12 * self.h)
        road = smooth_line([self.xy(u + bend, -self.h - reach), self.xy(u, -self.h - 0.35 * reach), gate, self.xy(u, end)], step=2)
        Earthwork.build(
            self.site,
            [
                {
                    "points_xy": road,
                    "width_m": width,
                    "road_class": "service",
                    "turning": "none",
                    "material": "asphalt_weathered" if paved else "gravel_road",
                }
            ],
        )
        return gate

    def put(self, name, u, v, yaw=0, role="", *, params=None, **options):
        angle = self.yaw + yaw
        if params:
            options["variant"] = self.site.pool.variants(name, lambda r, i: (params, {}), group=str(params), size=1)[0]
        variant = options.get("variant")
        if not variant:
            variant = self.site.pool.draw(name, self.site.rng(name, u, v), near=self.xy(u, v))
            options["variant"] = variant
        # Keep even asymmetric footprints inside the wall on a smaller bench.
        b = self.site.box(variant, u, v, yaw, options.get("scale", 1))
        if any(max(abs(x), abs(y)) > self.h - 0.9 for x, y in b.corners()):
            return None
        p = self.site.place(name, *self.xy(u, v), angle, role=role, gap=0.3, **options)
        if p and not p.over:
            self.site.spread(p.box, 1.6, wear=0.73, gravel=0.88 if role in ("power", "motor_pool", "fuel") else 0.25)
        return p

    def summary(self, kind, density):
        placed = self.site.placements[self.first :]
        return {
            "type": kind,
            "density": density,
            "center": [self.x, self.y],
            "extent_m": self.h,
            "axis_deg": math.degrees(self.yaw),
            "placements": len(placed),
            "structures": sum(p.asset.structure for p in placed),
            "roles": dict(Counter(p.role for p in placed)),
        }


def _tracks(base, points):
    """Parallel wheel paths on the inside and outside of each turn."""
    line = np.array(smooth_line([base.xy(*p) for p in points], step=0.7, sigma=3.5))
    tangent = np.gradient(line, axis=0)
    normal = tangent[:, ::-1] * [-1, 1] / np.maximum(0.01, np.linalg.norm(tangent, axis=1, keepdims=True))
    base.site.path(line, 3.6, 0.84, gravel=0.72)
    for offset in (-0.94, 0.94):
        base.site.path(line + normal * offset, 0.86, 1, gravel=1)


def _checkpoint(base):
    site, h = base.site, base.h
    gate = base.access(0, -h, 8)
    networks.build_perimeter(
        site, base.wall, "hesco", gates=[(*gate, 12)], open_roads=False, courses=2, razor_wire=True, gate="boom", gate_state="open"
    )
    for i in (-1, 1):
        for j in (-1, 1):
            base.put("perimeter_security_watchtower", i * (h - 9), j * (h - 9), math.atan2(j, i) - QUARTER, "watch")
    if h < 32:
        base.put("sandbag_bunker_revetment", -7, -h + 5, math.pi, "guard")
        return
    # The model already contains three alternating Jersey rows on its +Y
    # approach. Face them outward, with the lane midpoint on the supply road.
    base.put("military_checkpoint_gatehouse", 2.55, -h + 19, math.pi, role="gate", params={"barrier_open": 1, "wedge_raised": 0})
    # A traffic marshal stands off the kerb clear of both the wedge and bollards.
    base.put("life_guard_personnel", 4.3, -h + 25.4, -2.58, "sentry")
    base.put("high_mast_interchange_light", -9, -h + 9, role="light")
    for side in (-1, 1):
        base.put("hesco_bastion_barrier_wall", 13.6 * side, -h + 2.3, role="guard")
    site.spread(base.box(0, -h + 14, 19, 29), 2, wear=0.95, gravel=0.54)
    _tracks(base, [(0, -h - 8), (1.85, -h + 3.9), (-1.85, -h + 7.3), (1.85, -h + 10.9), (1.85, -h + 23), (0, -h + 31)])
    for side in (-1, 1):
        site.linear("t_wall", [base.xy(11 * side, -h + 1), base.xy(11 * side, -h + 22)])
    dressing.dress(site, dressing.Zone.open(*base.xy(-20, -h + 10), base.yaw + math.pi, 14, 13), dressing.GuardPost())
    if h >= 55:
        site.linear("jersey", [base.xy(7, -h + 31), base.xy(19, -h + 32)], color="yellow")
        _tracks(base, [(0, -h + 28), (0, -h + 38), (0, 0)])


def _billets(base, density):
    site, h = base.site, base.h
    n = max(1, int((h - 12) // 13))
    rows = 1 + int(h >= 58) + int(h >= 81 and density > 0.6)
    for row in range(rows):
        v = h - 25 - row * 21
        for i in range(min(n, 1 + int(density * n))):
            name = "construction_site_trailer" if (i + row) % 3 == 1 else "quonset_hut"
            u = -h + 10 + i * 13
            turn = QUARTER if name == "construction_site_trailer" else math.pi * (1 - row % 2)

            def billet(rng, k, name=name, door=(i + row) % 3):
                params, env = facade_params(name, {"width": 10, "depth": 13}, rng, age=rng.random())
                params["door_position"] = round((door + rng.uniform(0.2, 0.8)) / 3, 3)
                return params, env

            variant = site.pool.variants(name, billet, group=f"billet-{row}-{i}", size=1)[0]
            p = base.put(name, u, v, turn, "billet", variant=variant)
            if p:
                site.path(
                    [p.anchor("door")[:2], base.xy(u, v + (10 if row % 2 else -10)), base.xy(0, v + (10 if row % 2 else -10))], 1.1
                )
    base.put("plastic_water_tanks_pair", -h + 21, h - 6, role="water")
    base.put("portable_site_toilet_bank", -h + 33, h - 6, math.pi, "sanitation")
    base.put("communal_tap_stand", -h + 26, h - 7, math.pi, "sanitation")


def _flight_line(base, density):
    site, h = base.site, base.h
    for i, aircraft in enumerate(("utility_helicopter", "attack_helicopter", "heavy_lift_firefighting_heli")):
        u, v = -h + 14 + i * 24, -h + 26
        if u > -14 or i > 1 and density < 0.35:
            break
        if base.put("portable_helipad_mat_zone", u, v, role="helipad", own_ground=True):
            helicopter = base.put(aircraft, u, v, 0.12 * (i - 1), "aircraft", over=True, params={"apron": 0})
            if helicopter:
                helicopter.lift = 0.06
    base.put("windsock_mast_assembly", -h + 26, -h + 9)
    base.put("wildfire_retardant_bladder_pad", -h + 42, -h + 8, role="water_storage")
    if h >= 59:
        v = -h + 49
        site.spread(base.box(-h / 2, v, h - 14, 14), 2, wear=0.95, gravel=0.94, clear=1)
        base.put("male_recon_uav_drone", -h + 18, v, -QUARTER, "aircraft", params={"apron": 0})
        base.put("radiometric_tarp_calibration_pad", -h + 13, v + 17, role="calibration")
        base.put("aerial_photogrammetry_gcp_target", -h + 24, v + 17, role="calibration")


def build_forward_ops_base(site: Site, density: float, *, extent=None) -> dict:
    base = _Compound(site, extent, 104)
    h, rng = base.h, site.rng("dispatch")
    site.spread(base.wall, 3, wear=0.28, gravel=0.12, clear=2)
    t = site.terrain
    distance = beyond(base.wall, t.X, t.Y)
    margin = np.clip(0.34 * (h - 48) + 4 * site.broad + 1.6 * site.fine, 4.5, 22)
    site.cleared |= distance < margin
    cut = smoothstep(margin + 3, 5, distance) * smoothstep(0, 2, distance)
    site.wear = np.maximum(site.wear, 0.12 * cut)
    # A patrol track just outside the wire follows the rounded corners of the cut.
    lane = smoothstep(2.25, 0.55, abs(distance - 4.2 + 0.32 * site.broad))
    site.gravel = np.maximum(site.gravel, 0.34 * lane)
    site.wear = np.maximum(site.wear, 0.56 * lane)
    _checkpoint(base)
    # Operations and signals adjoin the central cross lane.
    u, v = 0.21 * h, 0.23 * h
    if base.put("incident_command_tent_hub", u, v, math.pi, "command"):
        base.put(
            "camouflage_net_canopy",
            u,
            v,
            math.pi,
            "cover",
            params={"scheme": "desert", "width": 10.5, "depth": 9, "height": 3.6},
            scale=1.92,
            over=True,
        )
    base.put("commercial_modular", u + 23, v, math.pi, "command")
    base.put("mobile_cell_cow_trailer", u + 7, v + 14, role="signals")
    base.put("vsat_rooftop_dish_assembly", u - 4, v + 12, role="signals")
    base.put("guyed_broadcast_mast", h - 32, h - 33, role="signals")
    base.put("phased_array_radar_facility", 20, h - 23, math.pi, "radar")
    base.put("mobile_radar_command_truck", 20, h - 40, 0.08, "radar")
    base.put("parabolic_satcom_dish_large", h - 13, v, -0.3, "signals")
    base.put("automated_weather_station_asos", 12, h - 6, role="weather")
    if h > 44:
        site.linear("t_wall", [base.xy(u - 10, v + 7), base.xy(u - 10, v - 9), base.xy(u + 7, v - 9)])
    _billets(base, density)
    _flight_line(base, density)
    if h >= 55:
        site.spread(base.box(h * 0.51, -h * 0.26, h - 15, 17), 3, wear=0.9, gravel=0.67)
        site.spread(base.box(u + 12, v, 45, 22), 3, wear=0.78, gravel=0.6)
        site.spread(base.box(h / 2, -h + 16, h - 24, 19), 3, wear=0.89, gravel=0.69)
        _tracks(base, [(0, -h + 32), (-10, -h + 40), (-h + 25, -h + 40), (-h + 13, -h + 36), (-h + 13, -h + 27)])
        _tracks(base, [(0, 0), (u + 21, 0), (u + 29, 5), (u + 31, v)])
        _tracks(base, [(h - 15, -h + 19), (h - 8, -h + 25), (h - 7, -h * 0.26), (h - 14, -9), (h - 25, -7), (0, -7)])
    fleet = [
        "main_battle_tank",
        "wheeled_apc_carrier",
        "tactical_utility_4x4",
        "military_cargo_6x6_truck",
        "ambulance_box_truck",
        "fire_engine_pumper",
    ]
    fleet += ["tactical_utility_4x4", "military_cargo_6x6_truck"] * round(2 * density)
    for i, name in enumerate(fleet):
        x, y = 14 + i * 6.7, -0.26 * h + rng.uniform(-1.2, 1.2)
        p = base.put(name, x, y, QUARTER + rng.uniform(-0.42, 0.22), "motor_pool")
        if p:
            _tracks(base, [(x, y), (x - 1, y + 9), (x - 4, -3), (x - 10, 0), (0, 0)])
    if h > 36:
        dressing.dress(site, dressing.Zone.open(*base.xy(h * 0.5, -0.26 * h), base.yaw, h - 12, 21), dressing.MotorPool())
        base.put("military_ammo_ration_cases", 14, -0.26 * h - 9, 0.2, "stores")
        # Leave an unbroken fence around the pit even if a smaller compound
        # brings the motor bays or the radar station closer to the lee wall.
        for station in (-h + 47, 4, h - 24, -h + 21):
            zone = dressing.Zone.open(*base.xy(h - 10, station), base.yaw + QUARTER, 13, 13)
            if not site.solids.blocked(zone.ground, 0.4):
                networks.build_perimeter(site, zone.ground, "chain_link", gates=[zone.way_in])
                dressing.dress(site, zone, dressing.RefusePoint())
                break
    base.put("horizontal_propane_bullet_tank", -h + 42, 10, role="fuel")
    base.put("backup_diesel_generator_enclosure", -15, 14, role="power")
    yard = dressing.Zone.open(*base.xy(max(-16, 10 - h), 4), base.yaw, 17, 10)
    site.spread(yard.ground, 2.5, wear=0.88, gravel=0.91)
    dressing.dress(site, yard, dressing.GeneratorFarm(units=2 + round(3 * density)))
    site.tread(base.x, base.y, min(12, h * 0.2), 0.82, gravel=0.78)
    _tracks(base, [(-h + 5, 0), (0, 0), (h - 17, 0), (h - 6, -6), (h - 6, -0.26 * h)])
    _tracks(base, [(0, 0), (0, h - 14)])
    # The maintenance line shares a stores lane with the heavy transport bay.
    for i in range(2 + round(4 * density)):
        base.put(
            "intermodal_shipping_container",
            22 + i * 9,
            -h + 9,
            rng.normal(0, 0.035),
            "supply",
            params={"length_ft": 20, "rust": round(rng.uniform(0.35, 1.4), 2)},
        )
    base.put("industrial_warehouse_forklift", 25, -h + 16, 0.71, "supply")
    base.put("stacked_wood_pallets", 34, -h + 15, 0.13, "supply")
    for i in range(1 + round(3 * density)):
        base.put("military_ammo_ration_cases", 31 + i * 2, -h + 19, rng.normal(0, 0.13), "stores")
    if h > 67:
        _tracks(base, [(0, -h + 51), (25, -h + 54), (36, -h + 47), (36, -h + 28), (44, -h + 20), (h - 20, -h + 20)])

    def group(*roles):
        return [p for p in site.placements[base.first :] if p.role in roles]

    # Continue the stone pad to the outlying reels and satellite generators.
    for p in group("power"):
        site.spread(p.box, 1.6, wear=0.9, gravel=0.95)
    if generators := [p for p in group("power") if "generator" in p.variant.asset]:
        networks.route_camp_cables(site, generators, group("command", "signals", "billet", "radar", "light", "watch"))
    if tanks := group("water"):
        networks.route_water_pipes(site, tanks, group("sanitation"), group("billet"))
    return base.summary("forward_ops_base", density)


PRESETS: dict[str, dict] = {
    "forward_ops_base": {
        "builder": build_forward_ops_base,
        "climate": "arid",
        "purpose": "airfield",
        "ground": GroundCover("granitic", grass=0.35, cured=0.84),
        "ground_biome": "camp_earth",
        "surround_biome": "arid_chaparral",
        "default_size": 240,
        "description": "Fortified forward base with a screened checkpoint, signals, billets and flight line.",
    }
}
