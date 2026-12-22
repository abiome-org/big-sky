"""Tidal ports. Local X follows the cope, +Y points out to sea, and Z is height above tide."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from ..contract import HydroBody, HydroContract
from ..dressing import MarketBay, Workshop, Zone, dress
from ..earthwork import Earthwork
from ..facades import facade_params
from ..geometry import lerp, resolve_density, rotate, smoothstep
from ..ground import GroundCover
from ..hydrology import FIRST_ID, SEA
from ..networks import build_perimeter
from ..site import Site

TURN = math.pi / 2
PORT_MOLE = ((157, 0), (156, 85), (54, 114))
FERRY_MOLE = ((154, 0), (151, 98), (128, 114))
COVE_MOLE = ((-110, 66), (-77, 94), (-36, 98))


class _Waterfront:
    def __init__(self, site: Site, density, extent):
        self.site = site
        self.density = resolve_density(density)
        self.rng = site.rng("waterfront")
        t = site.terrain
        sea = site.region.water_level_m if site.region else None
        if sea is None and site.hydro:
            for body in site.hydro.bodies:
                if body.kind == "sea":
                    sea = np.nanmedian(site.hydro.surface[site.hydro.body == body.code])
        self.sea = float(sea if sea is not None else np.median(t.dem))
        self.half = min(t.size) / 2
        self.reach = min(self.half - 4, extent or self.half)
        # Face the open side of this regional window. Keep the cope on DEM rows so
        # that even a vertical cut between two soundings has a straight edge.
        x, y = t.center
        slope = np.clip(t.dem[::8, ::8] - self.sea, -5, 5)
        fall = [(slope * (grid[::8, ::8] - c)).mean() for grid, c in ((t.X, x), (t.Y, y))]
        self.yaw = round(math.atan2(fall[0], -fall[1]) / TURN) * TURN
        self.offset = round(min(18, self.half * 0.08))
        dx, dy = rotate(0, self.offset, self.yaw)
        self.origin = round(x + dx, 6), round(y + dy, 6)
        self.u, self.v = rotate(t.X - self.origin[0], t.Y - self.origin[1], -self.yaw)
        self.v = np.round(self.v, 6)
        site.camp_center = self.origin

    def xy(self, u, v):
        x, y = rotate(u, v, self.yaw)
        return round(float(x + self.origin[0]), 3), round(float(y + self.origin[1]), 3)

    def line(self, *points):
        return [self.xy(*p) for p in points]

    def form(self, bed, apron, mole, *, canal=None):
        """Join reclaimed land and dredged water back to the regional bed at the rim."""
        s, t = self.site, self.site.terrain
        u, v = self.u, self.v
        # A graded rubble core rises to the -1.6 m toe of each armour unit.
        # Its windward slope carries the breaking surf, leaving the lee quiet.
        surf = np.zeros_like(bed)
        for (x, y), (end_x, end_y) in pairwise(mole):
            dx, dy = end_x - x, end_y - y
            station = np.clip(((u - x) * dx + (v - y) * dy) / (dx * dx + dy * dy), 0, 1)
            d = np.hypot(u - x - station * dx, v - y - station * dy)
            bed = np.maximum(bed, -1.36 - 0.65 * np.maximum(d - 4.5, 0))
            windward = (v - y) * dx > (u - x) * dy
            surf = np.maximum(surf, np.exp(-(((d - 4) / 1.7) ** 2)) * np.where(windward, 1, 0.2))
        rim = self.half - np.maximum(abs(u), abs(v + self.offset))
        # The outermost tanker station is only 17.5 m inside the window.
        share = smoothstep(0, min(16 if canal is not None else 30, self.half * 0.16), rim)
        t.dem += (self.sea + bed - t.dem) * share
        z = t.dem - self.sea
        wet = z < 0
        surface = np.where(wet, self.sea, np.nan)
        body = np.where(wet, SEA, 0).astype("u1")
        bodies = [HydroBody(FIRST_ID + SEA, SEA, "sea", 0.04)]
        if canal is not None:
            # The miter leaves retain a head behind the outer gates.
            code = SEA + 1
            bodies.append(HydroBody(FIRST_ID + code, code, "canal", 0.36))
            lock = canal & (z < 1.5) & (share == 1)
            surface[lock], body[lock] = self.sea + 1.5, code
            wet |= lock
        foam = np.maximum(surf, smoothstep(-1.1, -0.1, z)) * wet * np.clip(0.36 + 0.45 * s.fine, 0, 1)
        t.hydro = s.hydro = HydroContract(surface, body, bodies, foam=foam)
        t.analyze()
        s.natural_slope = t.slope.copy()
        s.cleared |= wet | apron
        s.wear[apron] = np.clip(0.93 + 0.07 * s.broad[apron], 0, 1)
        s.gravel[apron] = np.clip(0.8 + 0.13 * s.fine[apron], 0, 1)
        s.moisture = np.where(apron, 0.14, np.maximum(0.33 * t.wetness, smoothstep(6, 0, t.water_distance)))
        t.moisture = s.moisture

    def put(self, name, u, v, turn=0, *, height=None, afloat=False, role="", scale=1, **params):
        s, t = self.site, self.site.terrain
        x, y = self.xy(u, v)
        if max(abs(u), abs(v + self.offset)) >= self.half - 3:
            return None
        if afloat:
            level = t.sample(s.hydro.surface, x, y)
            if not math.isfinite(level) or level <= t.elevation(x, y):
                return None
            height = level - self.sea
        # Do not generate a plugin's standalone sea or wake over the tile's hydro.
        if name in (
            "panamax_container_ship",
            "bulk_carrier_cargo_ship",
            "oil_product_tanker_ship",
            "harbor_tugboat",
            "roro_vehicle_ferry",
        ):
            params.update(sea_radius=0, speed=0)
        elif (afloat and name != "aquaculture_fish_cage_ring") or name in (
            "concrete_quay_bollard_fender",
            "coastal_breakwater_tetrapods",
            "coastal_sea_stack_arch",
        ):
            params["water_plane"] = 0

        facade = name in ("mediterranean_stone_house", "street_market_canopy_stall")

        def finish(rng, k):
            if facade:
                room = {"width": 10 if role == "market" else 16, "depth": 13}
                return facade_params(name, room, rng, role=role)
            return params, {"weathering": rng.uniform(0.32, 0.82), "age": rng.uniform(0.18, 0.85)}

        group = f"{role}:{u},{v}" if facade else str(params)
        variant = s.pool.draw(name, self.rng, finish, group=group, size=4, near=(x, y))
        p = s.place(name, x, y, self.yaw + turn, role=role, over=height is not None, variant=variant, scale=float(scale), gap=0.15)
        if p and height is not None:
            p.pad = p.align = False
            p.lift = self.sea + height - t.elevation(x, y)
        return p

    def road(self, width, *points, kind="service"):
        return {
            "points_xy": self.line(*points),
            "width_m": width,
            "road_class": kind,
            "material": "asphalt_weathered",
            "curb": "no",
            "sidewalk": "none",
            "has_centerline": width >= 7,
        }

    def pave(self, roads):
        # Earthwork smooths the whole DEM, including the engineered vertical face.
        # Retain the surveyed soundings and the cope along the water's edge.
        t = self.site.terrain
        shore = t.water_distance <= 2
        soundings = t.dem[shore]
        Earthwork.build(self.site, roads, rain=0)
        t.dem[shore] = soundings

    def landside(self, station, width, sides=(-1, 1)):
        """Choose the dry end with the smallest climb, then follow the coast beyond the gate."""
        t = self.site.terrain
        exits = []
        for side in sides:
            for v in np.arange(station - 24, station + 13, 2):
                levels = np.array([t.elevation(*self.xy(side * self.half, v + d)) - self.sea for d in (-width / 2, 0, width / 2)])
                cost = max(abs(levels - 3)) + 0.16 * abs(v - station) + 20 * max(0, 1 - min(levels))
                exits.append((cost, side, v))
        _, side, end = min(exits)
        return side, (side * self.half, end)

    def stripe(self, a, b, width=0.16, tint=0.63):
        road = self.road(width, a, b)
        road.update(
            instance_id=self.site.issue_id(), road_class="primary", surface="draped", material="edge_paint", road_tint=[tint] * 3
        )
        self.site.roads.append(road)

    def armour(self, mole):
        for a, b in pairwise(mole):
            self.run(a, b)

    def run(self, a, b):
        """Interlock neighbouring 16 m courses of armour along a mole."""
        du, dv = b[0] - a[0], b[1] - a[1]
        count = max(1, round(math.hypot(du, dv) / 13))
        for i in range(count):
            f = (i + 0.5) / count
            self.put("coastal_breakwater_tetrapods", a[0] + f * du, a[1] + f * dv, math.atan2(dv, du), height=0, role="breakwater")

    def buoy(self, u, v, number):
        self.put("channel_navigation_buoy", u, v, afloat=True, color="red" if number % 2 == 0 else "green", number=number)

    def wall(self, a, b):
        count = max(1, round((b - a) / 22))
        length = (b - a) / count
        for i in range(count):
            self.put("concrete_quay_bollard_fender", a + (i + 0.5) * length, -5, height=0, length=length)

    def summary(self, name):
        return {
            "type": name,
            "density": self.density,
            "quay_xy": list(self.origin),
            "quay_yaw_deg": math.degrees(self.yaw),
            "water_level_m": self.sea,
            "berths": sum(p.role == "berthed" for p in self.site.placements),
        }


def _terminal(h, lock=False):
    s, u, v = h.site, h.u, h.v
    # The footing is inside the cope. The first water cell lies behind the
    # vertical concrete face, with full depth at the ship's side.
    bed = np.where(v < -0.65, 2.98, -12 + 0.3 * s.broad)
    back = smoothstep(-126, -201, v + 4 * s.broad)
    bed = lerp(bed, np.maximum(s.terrain.dem - h.sea, 3), back)
    canal = None
    if lock:
        # An approach embankment at either end of the lifted bridge deck.
        banks = smoothstep(43, 64, abs(u + 50)) * smoothstep(95, 69, abs(u + 50))
        bed += 8.2 * banks * smoothstep(26, 6, abs(v + 69))
        inlet = (abs(u + 67) < 4.3) & (v > -138)
        bed = np.where(inlet & (v < 0), -4.8, bed)
        # Concrete dolphin piles reach the shelf under the manifold.
        shelf = np.maximum(abs(u + 135) - 7, abs(v - 8.5) - 4.5)
        bed = np.maximum(bed, -3.1 - np.maximum(0, shelf) * 3)
        canal = inlet & (v < -12.6 + 0.405 * abs(u + 67))
    apron = (abs(u) < 169) & (v < 0) & (v > -131) & (bed > 0)
    h.form(bed, apron, FERRY_MOLE if lock else PORT_MOLE, canal=canal)


def _yard(h):
    # The RTG model includes the two bays between its tyres. Extend those
    # stacks on a 13.1 m pitch and keep the truck lanes free.
    rng = h.rng
    gantries = {rng.choice((-139, -103)): 1, rng.choice((-67, -31, 5)): 2}
    for x in (-139, -103, -67, -31, 5):
        if x in gantries:
            h.put(
                "rubber_tired_gantry_rtg",
                x,
                -66.9 - 13.1 * gantries[x],
                height=3,
                trolley_row=int(rng.integers(0, 6)),
                hoist=rng.uniform(9, 12.5),
            )
        for bay in range(4):
            if x in gantries and bay in (gantries[x], gantries[x] + 1):
                continue
            y = -66.9 - bay * 13.1
            for dx in (-5.8, 2.9):
                if rng.random() < 0.17:
                    h.put("stacked_container_bay", x + dx, y, height=2.99)
                    continue
                line = rng.choice(("oxblood", "navy", "forest", "grey"))
                for lane in (-2.8, 0, 2.8):
                    count = int(rng.binomial(4, 0.25 + 0.46 * h.density)) if rng.random() > 0.16 else 0
                    for tier in range(count):
                        color = line if rng.random() < 0.6 else rng.choice(("oxblood", "navy", "forest", "grey"))
                        h.put("intermodal_shipping_container", x + dx + lane, y, height=2.99 + 2.591 * tier, color=str(color))
    h.put("container_reach_stacker", 32, -73, TURN, height=3)
    for x in (-154, -85, -12, 60, 136):
        for y in (-47, -110):
            h.put("high_mast_interchange_light", x, y)
    for x in (-85, -13):
        h.put("flatbed_freight_truck", x, rng.uniform(-95, -79), TURN)
    h.put("industrial_warehouse_silo", 53, -84, silos=1, width=26, depth=17, docks=3)
    h.put("steel_mill_gantry_bay", 109, -89, TURN, length=24, bridge_position=0.68)
    for x, y in ((44, -67), (52, -66), (70, -70), (92, -76)):
        h.put("palletized_freight_yard_stack", x, y, rng.uniform(-0.12, 0.12))
    h.put("box_delivery_truck", 96, -93, -TURN)
    h.put("industrial_warehouse_forklift", 96, -68, -0.4)
    h.put("semi_tractor_trailer_53ft", 144, -80, TURN)
    dress(h.site, Zone.open(*h.xy(37, -99), h.yaw, 14, 12), Workshop(tyres=False))


def build_container_port(site: Site, density, *, extent=None):
    h = _Waterfront(site, density, extent)
    _terminal(h)
    reach = min(162, h.reach - 6)
    if reach > 40 and h.half > 59:
        roads = [h.road(9, (a, -54), (b, -54)) for a, b in pairwise((-reach, 0, reach))]
        if h.half > 125:
            roads.append(h.road(9, (-reach, -120), (reach, -120)))
            roads += [h.road(8, (x, -54), (x, -120)) for x in (-reach, reach)]
            roads += [h.road(8, (0, -54), (0, -26)), h.road(8, (0, -26), (reach - 24, -26))]
            side, edge = h.landside(-120, 10)
            roads.append(h.road(10, (side * reach, -120), edge, kind="primary"))
            site.tread(*h.xy(side * reach, -120), 14, 1, gravel=0.94)
        h.pave(roads)
        fence = h.line((-reach - 4, -39), (reach + 4, -39), (reach + 4, -min(129, h.half)), (-reach - 4, -min(129, h.half)))
        build_perimeter(site, fence, "chain_link", gates=[h.xy(0, -39)], gate_width=13, gate_state="open")
    # Each STS carries a 68 m caisson with its seaward rail 3.5 m behind the
    # face. The loader has the same setback and a shorter 38 m apron.
    berth = -80 if h.half >= 165 else 0
    if h.half < 75:
        h.wall(-min(48, h.half - 4), min(48, h.half - 4))
        h.put("harbor_tugboat", 0, 7, afloat=True, role="berthed")
        h.put("container_reach_stacker", 0, -17, TURN, height=3)
        for x in (-32, -21, -10, 10, 21, 32):
            h.put("stacked_container_bay", x, -18, height=2.99)
        return h.summary("container_port")
    for x, trolley, hoist, reach_m in ((berth - 34, -12, 10, 37), (berth + 34, 15, 23, 48)):
        h.put("ship_to_shore_gantry_crane", x, -3.5, height=3, trolley=trolley, hoist=hoist, outreach=reach_m)
    if berth:
        for y in (-14.5, -20.5, -35.5, -43.5):
            h.stripe((-148, y), (-7, y))
        for x in range(-146, -10, 9):
            h.stripe((x, -39.5), (x + 4, -39.5), tint=h.rng.uniform(0.32, 0.68))
        for x, y, angle in ((-27, -11.8, 2.7), (-25, -10.6, 2.3), (-102, -24, 1.4), (-88, -38, 0.3)):
            h.put("life_field_worker" if y > -30 else "life_pedestrian_walker", x, y, angle, height=3.004, style="workwear")
    if berth != 0:
        h.wall(-12, 59)
        h.put("bulk_port_ship_loader", 78, -3.5, height=3, reach=19, chute_z=6)
        h.wall(97, 145)
    h.put("panamax_container_ship", berth, 12.7, afloat=True, role="berthed", load=0.61 + 0.35 * h.density)
    if berth != 0:
        h.put("bulk_carrier_cargo_ship", 78, 11.8, math.pi, afloat=True, role="berthed")
    h.put("coastal_seawall_revetment", -158, 0, height=0)
    h.armour(PORT_MOLE)
    h.put("river_push_tug_barge", 46, 64, -0.09, afloat=True)
    h.put("harbor_tugboat", h.rng.uniform(-70, -32), h.rng.uniform(45, 55), 0.35, afloat=True)
    h.put("coast_guard_patrol_cutter", -112, h.rng.uniform(80, 120), 0.14, afloat=True)
    for k in range(3):
        h.buoy(-45, 84 + k * 37, 6 - 2 * k)
        h.buoy(34, 84 + k * 37, 5 - 2 * k)
    _yard(h)
    return h.summary("container_port")


def build_ferry_lock_harbour(site: Site, density, *, extent=None):
    """A lock between a naval basin and an isolated fuel berth, with a stern-loading ferry slip."""
    h = _Waterfront(site, density, extent)
    _terminal(h, lock=True)
    if h.reach > 120:
        h.pave([h.road(9, (95, -14), (95, -96)), h.road(9, (95, -96), (25, -96)), h.road(8, (25, -96), (25, -22))])
    h.put("canal_lock_miter_gate", -67, -11, height=3, upper_level=-1.5, lower_level=-3)
    h.put("suspension_bridge_tower_bay", -50, -69, height=0, bay_length=22)
    h.wall(-52, 76)
    h.put("naval_frigate_warship", 12, 9.5, afloat=True, role="berthed", speed=0)
    h.wall(78, 112)
    h.put("roro_vehicle_ferry", 95, 41, TURN, role="berthed", afloat=True, load=h.density)
    h.put("marine_loading_arm_manifold", -135, 9, height=0)
    h.put("oil_product_tanker_ship", -135, 24.6, afloat=True, role="berthed")
    for u in (-166, -126):
        h.put("floating_roof_oil_tank", u, -32)
    h.put("chemical_tank_farm_bund", -143, -64)
    h.put("fuel_tanker_semi_truck", -129, -89)
    h.put("harbor_tugboat", -66, 64, -0.4, afloat=True)
    for i in range(3):
        h.buoy(79, 92 + 32 * i, 6 - 2 * i)
        h.buoy(115, 92 + 32 * i, 5 - 2 * i)
    h.armour(FERRY_MOLE)
    h.put("amphibious_hovercraft_lcac", 35, 41, -0.21, afloat=True, role="naval")
    # The deck projects to local +Y. Turn it inboard to keep the legs in the deep channel.
    if h.half >= 200:
        h.put("offshore_jackup_platform", -72, h.half - h.offset - 32, math.pi, height=0, water_radius=30)
    if h.reach > 120:
        build_perimeter(site, h.line((-44, -43), (64, -43), (64, -5), (-44, -5)), "chain_link")
        for x in (79, 111, 117, 123):
            for i in range(int(2 + h.density * 6)):
                h.put("suburban_vehicle", x, -19 - i * 7, TURN)
        for x in (-35, 42):
            h.put("pole_barn_equipment_shed", x, -28)
            h.put("high_mast_interchange_light", x + 13, -33)
        h.put("box_delivery_truck", -6, -22, TURN)
        h.put("corner_brick_shopfront", 141, -34)
        h.put("construction_site_trailer", 73, -65, TURN)
    return h.summary("ferry_lock_harbour")


def _cove(h):
    s, u, v = h.site, h.u, h.v
    # A spit curves around the protected shallows. Behind the beach a second
    # line of dunes separates the salt marsh from the promenade.
    shore = 12 + 0.26 * (u - 90) + 6 * np.sin(u / 14) + 3 * s.broad + 0.8 * s.fine
    distance = shore - v
    slope = lerp(0.116, 0.035, smoothstep(115, 145, u))
    beach = np.clip(distance * slope, -7, 4) + smoothstep(6, 24, distance) * (0.6 * s.broad + 0.18 * s.fine)
    beach += np.exp(-(((distance - 17) / 6) ** 2)) * (1.1 + 0.4 * s.broad)
    # A sloping ramp falls through tide alongside the fishing pier.
    ramp = smoothstep(6, 3, abs(u + 86))
    landing = lerp(2.76, 2.32, smoothstep(-10, 8, u))
    bed = np.where(v < 0, landing, -3.35 - 0.014 * v + 0.22 * s.broad)
    bed = lerp(bed, np.clip(0.54 - 0.14 * v, -3.7, 2.76), ramp * smoothstep(27, 10, v))
    bed = lerp(bed, beach, smoothstep(77, 98, u))
    # Outside the sill the pen nets hang 4.6 m below their collars.
    bed = lerp(bed, np.minimum(bed, -7.5 + 0.4 * s.broad), smoothstep(62, 95, v))
    # Hard rock forms the upwind headland. Leave a level shoulder for the light.
    r = np.hypot((u + 126) * 1.23, v - 41)
    hill = 8.4 - 0.28 * np.maximum(0, r - 15) + smoothstep(14, 35, r) * (2.4 * s.broad + 0.43 * s.fine)
    bed = np.maximum(bed, lerp(hill, -8, smoothstep(-83, -69, u)))
    # Dredge a continuous tug berth through the toe of the headland.
    fairway = smoothstep(-76, -69, u) * smoothstep(-34, -42, u) * smoothstep(0, 7, v)
    bed = lerp(bed, np.minimum(bed, -4.7), fairway)
    bed = lerp(bed, np.maximum(2.5, s.terrain.dem - h.sea), smoothstep(-59, -118, v))
    apron = (u > -102) & (u < 78) & (v < 0) & (v > -58)
    h.form(bed, apron, COVE_MOLE)
    s.cleared |= (u > 74) & (distance < 16) | (r < 18) | (ramp > 0)


def _foreshore(h):
    rng = h.rng
    h.put("stone_lighthouse_tower", -126, 41, math.pi, height=8.4)
    h.put("coastal_sea_stack_arch", -106, 95, -0.38, height=0)
    t = h.site.terrain
    for phi in np.linspace(-0.35, 3.5, 23):
        r = rng.uniform(29, 46)
        u, v = -126 + r * math.cos(phi) / 1.23, 41 + r * math.sin(phi)
        base = t.elevation(*h.xy(u, v)) - h.sea
        h.put("granite_outcrop", u, v, rng.uniform(0, math.tau), scale=rng.uniform(0.47, 1.1), height=base - 0.35)
    h.armour(COVE_MOLE)
    # Read the wrack line back from the finished tidal surface so clusters
    # follow changes in both the estuary and the seed.
    for index, u in enumerate(np.arange(89, min(160, h.half - 17), 2.5)):
        levels = t.elevation(*h.xy(u, 0)) - h.sea
        if levels < 0:
            continue
        v = 0
        while v < 70 and t.elevation(*h.xy(u, v)) > h.sea:
            v += 0.5
        if u < 130:
            for _ in range(3):
                h.put(
                    "coastal_sea_oats_dune",
                    u + rng.uniform(-1, 1),
                    v - rng.uniform(9, 23),
                    rng.uniform(-0.5, 0.5),
                    scale=rng.uniform(0.58, 1.15),
                )
        else:
            if index % 2 == 0:
                h.put("mangrove_cluster", u, v + rng.uniform(-7, 4), rng.uniform(0, math.tau), height=0, scale=rng.uniform(0.8, 1.3))
            # This landform extends 63 m beyond its centre. Submerge the
            # outer skirt and let only the scarp and wrack breach the tide.
            if index == 23:
                h.put("tidal_mudflat_driftwood_bank", u, v + 2, 0.2, height=0.015, scale=0.4, length=32, width=14, stage=0.54)
    for i in range(3):
        h.put("aquaculture_fish_cage_ring", 65 + i * 26, 111 + i * 7, 0.24, afloat=True, water_radius=20)
    for i in range(3):
        h.buoy(-25, 73 + 31 * i, 6 - 2 * i)
        h.buoy(16, 73 + 31 * i, 5 - 2 * i)


def _piers(h):
    for x in (-53, -16):
        for i in range(3):
            h.put("timber_pilings_pier_section", x, 8.8 + i * 18, TURN, afloat=True, role="pier")
    for x, y, color in ((-61, 16, (0.018, 0.08, 0.12)), (-45, 36, (0.17, 0.035, 0.018)), (-24, 18, (0.012, 0.062, 0.052))):
        h.put(
            "commercial_fishing_trawler", x, y, TURN, afloat=True, role="berthed", paint_r=color[0], paint_g=color[1], paint_b=color[2]
        )
    h.put("harbor_tugboat", -63, 45, TURN, afloat=True, role="berthed")
    h.put("coast_guard_patrol_cutter", -8.2, 31, TURN, afloat=True, role="berthed")
    # Gangways finish 12.6 m behind the pontoon at +2.35 m. The fingers
    # are 8 m apart and project 7.5 m beyond the main walk.
    for x in (16, 40, 64):
        h.put("floating_marina_dock_slip", x, 13, afloat=True, length=24)
        for i in (-1, 1):
            if i == 1 or h.rng.random() < h.density:
                h.put("cruising_sailboat_moored", x + i * 4.45, 18, TURN, afloat=True, role="berthed", mooring=0)
            if i == -1 and (x == 16 or h.rng.random() < h.density):
                h.put("center_console_motorboat", x - 11.3, 15.8, TURN, afloat=True, role="berthed")
    trailer = h.put("boat_on_road_trailer", -86, -6, -TURN)
    if trailer:
        trailer.align = True


def _promenade(h):
    s = h.site
    if h.half > 112:
        # Continue behind the fishing sheds. The opposite end serves the beach.
        _, edge = h.landside(-35, 7, sides=(-1,))
        h.pave(
            [
                h.road(7, (-94, -22), (-30, -22)),
                h.road(7, (-30, -22), (76, -22)),
                h.road(7, (-94, -22), (-106, -25), edge),
                h.road(6, (-30, -22), (-30, -h.half - h.offset)),
            ]
        )
        s.path(h.line((-86, -19), (-86, 3)), 5.2, gravel=0.96)
        s.path(h.line((-69, -5), (74, -5), (99, -9)), 4, gravel=0.85)
        s.path(h.line((-94, -22), (-117, -9), (-128, 17), (-126, 35)), 2.7, gravel=0.62)
    for x in (-70, -39, -25):
        h.put("street_market_canopy_stall", x, -7, math.pi, role="market")
    for i, x in enumerate(range(-76, 77, 10)):
        if x in (-16, -56):
            continue
        palm = ("royal_palm", "date_palm", "california_fan_palm")[i // 6]
        # The crowns overhang the market and the road, the trunks occupy the verge.
        u = x + h.rng.uniform(-0.7, 0.7)
        grade = s.terrain.elevation(*h.xy(u, -13)) - h.sea
        h.put(palm, u, -13, h.rng.uniform(0, math.tau), height=grade, scale=h.rng.uniform(0.74, 1.07))
        if i % 2:
            h.put("ornamental_downtown_lamp_post", x + 3.8, -7)
    for _ in range(28):
        h.put(
            "coconut_palm", h.rng.uniform(82, 143), h.rng.uniform(-48, -9), h.rng.uniform(0, math.tau), scale=h.rng.uniform(0.56, 1.08)
        )
    for x in (-78, -53):
        h.put("pole_barn_equipment_shed", x, -43)
        h.put("box_delivery_truck", x + 1, -32)
    h.put("corner_brick_shopfront", -9, -43)
    for x in (12, 33, 57):
        h.put("mediterranean_stone_house", x, -43, role="shop" if x == 12 else "dwelling")
        h.put("suburban_vehicle", x + 3, -31, 0.1)
    if h.half > 90:
        dress(s, Zone.open(*h.xy(-39, -5), h.yaw, 12, 7), MarketBay())
        dress(s, Zone.open(*h.xy(-67, -34), h.yaw, 10, 9), Workshop(tyres=False))


def build_fishing_marina_coast(site: Site, density, *, extent=None):
    h = _Waterfront(site, density, extent)
    _cove(h)
    _promenade(h)
    _piers(h)
    _foreshore(h)
    return h.summary("fishing_marina_coast")


PRESETS: dict[str, dict] = {
    "container_port": {
        "builder": build_container_port,
        "climate": "coastal",
        "purpose": "harbour",
        "ground": GroundCover("granitic", grass=0.23, relief=0.04),
        "ground_biome": "camp_earth",
        "surround_biome": "mediterranean_savanna",
        "default_size": 420,
        "description": "Deepwater container and dry bulk berths, rail cranes and a bonded freight yard.",
    },
    "ferry_lock_harbour": {
        "builder": build_ferry_lock_harbour,
        "climate": "coastal",
        "purpose": "harbour",
        "ground": GroundCover("granitic", grass=0.28, relief=0.04),
        "ground_biome": "camp_earth",
        "surround_biome": "mediterranean_savanna",
        "default_size": 520,
        "description": "A ferry slip, naval quay and fuel jetty beside a tidal lock and suspension bridge.",
    },
    "fishing_marina_coast": {
        "builder": build_fishing_marina_coast,
        "climate": "coastal",
        "purpose": "harbour",
        "ground": GroundCover("sand", grass=0.19, cured=0.5, relief=0.09),
        "ground_biome": "mediterranean_savanna",
        "surround_biome": "mediterranean_savanna",
        "default_size": 360,
        "description": "A lighthouse and fishing village sheltering a yacht basin, dunes and mangroves.",
    },
}
