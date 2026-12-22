"""Populate an assembled site from its stalls, furniture, paths and places of work."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import replace

import numpy as np
from shapely import LineString, Polygon

from .catalog.life import ASSETS
from .catalog.lines import LINEARS
from .geometry import Box, CollisionIndex, beyond, overlaps, resolve_density, rotate
from .site import Placement, Site

_HALF_PI = math.pi / 2
_PATHS = {"path", "footpath", "footway", "sidewalk", "pedestrian"}


def _sidewalk(road, sign, station):
    """Match the curbed roads and slab ranges in tile_roads.cpp."""
    kind = road["road_class"]
    arterial = kind in ("primary", "secondary", "tertiary", "collector")
    marked = road["width_m"] >= 7 and road.get("has_centerline", arterial)
    if (
        (kind != "residential" and (not marked or kind in _PATHS | {"cycleway", "steps", "service", "driveway"}))
        or road["width_m"] < 5
        or road.get("material", "asphalt_weathered") != "asphalt_weathered"
        or road.get("curb") == "no"
    ):
        return False
    side = road.get("sidewalk", "")
    if side == "inferred":
        return any(k == sign and start <= station <= end for k, start, end in road.get("walk_ranges", ()))
    return side in ("", "both", "yes", "left" if sign > 0 else "right")


def _local(p: Placement, u: float, v: float):
    dx, dy = rotate(u * p.scale, v * p.scale, p.yaw)
    return p.x + dx, p.y + dy


def _first_chair(p: Placement):
    """Reproduce the unstacked first chair of monobloc_chair_table_set, facing local +Y.

    The tile reader and asset ABI each apply Seed::from_u64. The chair's
    Rng(seed.child("set")) draws two resin colours, then two coordinates
    for each of the four glasses if there is a table.
    """
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15

    def mix(x):
        x = (x + step) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    seed = p.variant.seed
    for _ in range(2):
        seed = mix(seed ^ 0x243F6A8885A308D3)
    tag = 14695981039346656037
    for c in b"set":
        tag = (tag ^ c) * 1099511628211 & mask
    state = mix(seed ^ mix(tag) ^ mix(0))
    table = p.variant.params.get("table", 1) > 0.5
    skip = 10 if table else 2
    start, jitter, radius, turn = ((mix(state + i * step) >> 40) / 2**24 for i in range(skip, skip + 4))
    a = math.tau * start + 0.56 * jitter - 0.28
    d = (0.74 if table else 0.72) + 0.23 * radius - 0.03
    return *_local(p, d * math.cos(a), d * math.sin(a)), p.yaw + a + math.pi + 0.8 * turn - 0.4


def _wire_midpoints(site: Site):
    """The middle conductor of an odd crossarm, including pole lean and parabolic sag."""
    poles = {}
    for p in site.poles:
        if p.cables % 2 == 0:
            continue
        lean = math.radians(p.lean_deg)
        dx, dy = rotate(p.height_m * math.sin(lean), 0, math.radians(p.arm_azimuth_deg))
        z = site.terrain.elevation(p.x, p.y) if p.ground_z is None else p.ground_z
        poles[p.instance_id] = (p.x + dx, p.y + dy, z + p.height_m * math.cos(lean))
    for line in site.power_lines:
        if line.kind != "hv" or (line.cables or 1) % 2 == 0:
            continue
        ids = line.poles or [end.pole for end in line.ends]
        if not all(i in poles for i in ids):
            continue
        (x, y, z), (u, v, w) = (poles[i] for i in ids)
        length = math.hypot(u - x, v - y)
        if length < 5 or abs(w - z) > 0.025 * length:
            continue
        sag = line.sag_m if line.sag_m is not None else min(length**2 / 2800, 0.04 * length)
        yield ((x + u) / 2, (y + v) / 2, (z + w) / 2 - sag, math.atan2(v - y, u - x) - _HALF_PI)


def _obstacles(site):
    """Footpaths are reserved in Site.solids. Walkers may use them but must clear adjacent traffic and fences."""
    index = CollisionIndex()
    for p in site.placements:
        index.add(p.box)
    for p in site.poles:
        index.add(Box(p.x, p.y, 0.16, 0.16))

    def segments(points, half):
        for (x, y), (u, v) in itertools.pairwise(points):
            d = math.hypot(u - x, v - y)
            if d:
                index.add(Box((x + u) / 2, (y + v) / 2, d / 2, half, (u - x) / d, (v - y) / d))

    for road in site.roads:
        if road["road_class"] not in _PATHS:
            segments(road["points_xy"], road["width_m"] / 2)
    for line in site.linears:
        kind = LINEARS[line.kind]
        if kind.group != "conduit" or line.kind == "drain":
            segments(line.points + (line.points[:1] if line.closed else []), kind.half)
    return index


def populate_life(
    site: Site,
    *,
    place_kind: str = "informal_settlement",
    density: float = 0.5,
    zones=(),
    camera_clear_xy=None,
    min_person_dist: float = 15.0,
    min_animal_dist: float = 6.0,
) -> dict:
    """Add site occupants after dressing. Counts distinguish placed models from individuals.

    Supply dressing Zones or (activity, Zone) pairs for open squares, pastures,
    orchards or work yards without a building. Camera clearance is measured
    to the nearest point of the footprint. Accept one XY pair or a sequence.
    """
    density = resolve_density(density)
    cameras = np.asarray(() if camera_clear_xy is None else camera_clear_xy, float).reshape(-1, 2)
    counts, totals = Counter(), Counter()
    sources = tuple(site.placements)
    terrain = site.terrain
    obstacles = _obstacles(site)
    rural = any(word in place_kind for word in ("farm", "rural", "pasture", "orchard", "valley", "vineyard"))
    village = rural or any(word in place_kind for word in ("informal", "camp", "village"))
    works = any(
        word in place_kind
        for word in ("fob", "base", "outpost", "airfield", "quarry", "port", "rail", "industr", "mine")
    )
    style = "workwear" if works else "rural" if rural else "informal" if village else "urban"

    def chance(rate):
        return rng.random() < min(1, density * rate)

    def put(kind, x, y, yaw, *, support=None, path=False, z=None, zone=None, **params):
        name = "life_" + kind
        entry = ASSETS[name]
        size = support.scale if support is not None and kind == "seated_person" else 1
        group = str(sorted(params.items()))
        variant = site.pool.draw(name, rng, lambda r, k: (params, {}), group=group)
        if kind == "conversing_group" and params.get("count") == 2:
            # A pair faces along local X. The third speaker is what normally fills the depth.
            variant = replace(variant, footprint=(1.779, 0.892, 0.001, -0.012))
        if params.get("mode") == "soaring":
            variant = replace(variant, footprint=(3.58, 7.26, 0.043, -0.002))
        elif params.get("species") == "gull":
            variant = replace(variant, footprint=(0.637, 2.727, 0, 0.001))
        elif params.get("species") == "crow":
            variant = replace(variant, footprint=(0.505, 2.002, 0, 0.001))
        box = site.box(variant, x, y, yaw, size)
        distance = min_person_dist if entry.category == "person" else min_animal_dist
        if any(beyond(box, *camera) < distance for camera in cameras):
            return False
        if zone and not all(zone.holds(*corner) for corner in box.corners()):
            return False
        if support is not None:
            if any(p is not support and overlaps(p.box, box, 0.025) for p in site.placements):
                return False
        elif z is None:
            gap = 1.55 if kind in ("goat_herd", "cattle_herd") else entry.clearance
            if obstacles.blocked(box, gap):
                return False
            if path and (
                terrain.sample(terrain.water_distance, x, y) < 0.8 or terrain.sample(terrain.slope, x, y) > 12
            ):
                return False
            if kind == "pedestrian_walker":
                ahead = box._replace(x=box.x + 0.8 * box.c, y=box.y + 0.8 * box.s, hx=box.hx + 0.36)
                if not site.inside(ahead) or obstacles.blocked(ahead, 0.08):
                    return False
        over = support is not None or z is not None or path
        p = site.place(
            name, float(x), float(y), float(yaw), variant=variant, role=entry.category, over=over, scale=size
        )
        if p is None:
            return False
        if z is not None:
            p.lift = float(z - terrain.elevation(x, y))
        elif support is not None:
            p.lift = float(support.lift + terrain.elevation(support.x, support.y) - terrain.elevation(x, y))
        if kind != "birds_flock":
            obstacles.add(box)
            if path:
                site.solids.add(box, entry.clearance)
        counts[name] += 1
        totals[entry.category] += params.get("count", 1)
        return True

    def beside(kind, p, *, front=False, **params):
        b = p.box
        w, d, cx, cy = ASSETS["life_" + kind].footprint
        reach = math.hypot(w / 2 + abs(cx), d / 2 + abs(cy))
        herd = kind in ("goat_herd", "cattle_herd")
        if herd:
            reach += 2.4
        for direction in [1] if front else [1, 0, 2, 3]:
            a = p.yaw + direction * _HALF_PI
            half, span = (b.hy, b.hx) if direction % 2 else (b.hx, b.hy)
            for fraction in (0, 0.61, -0.61):
                dx, dy = rotate(half + reach + max(p.asset.clearance, 0.35) + 0.05, fraction * span, a)
                # Grazers move along the verge. Traders and guards look out from their posts.
                yaw = a + (_HALF_PI if herd else 0 if kind in ("market_vendor", "guard_personnel") else math.pi)
                if put(kind, b.x + dx, b.y + dy, yaw + rng.uniform(-0.35, 0.35), **params):
                    return True
        return False

    def conversation(p):
        # Keep shoppers parallel to the counter. At a tap the line of cans
        # often takes the centre, leaving standing room on either side.
        b = p.box
        for count in (2,) if p.role in ("market", "tap", "shelter") else (3, 2):
            step = (0.55 if count == 2 else 0.98) + max(p.asset.clearance, 0.21)
            offsets = (0, 1.45, -1.45, 2.6, -2.6) if p.role == "tap" else (0, 0.62 * b.hx, -0.62 * b.hx)
            for u in offsets:
                for extra in (0, 0.95):
                    dx, dy = rotate(u, b.hy + step + extra, p.yaw)
                    if put("conversing_group", b.x + dx, b.y + dy, p.yaw + rng.uniform(-0.22, 0.22), count=count, style=style, path=True):
                        return True

    def flock(x, y, z, yaw, species="pigeon"):
        put("birds_flock", x, y, yaw, z=z, species=species, mode="perched", count=int(rng.integers(2, 5)))

    for p in sources:
        name = p.variant.asset
        rng = site.rng("life", name, p.x, p.y)
        facing = p.yaw + _HALF_PI
        base = terrain.elevation(p.x, p.y) + p.lift
        if name == "monobloc_chair_table_set" and chance(2 if village else 1.12):
            put("seated_person", *_first_chair(p), support=p, seat_height=0.409, style=style)
        elif name == "concrete_planter_bench_bay" and chance(1.1):
            put(
                "seated_person",
                *_local(p, -0.92, 0.34),
                facing,
                support=p,
                z=base + 0.15 * p.scale,
                seat_height=0.511,
                style=style,
            )
        elif name == "street_market_canopy_stall":
            if density:
                stalls = int(p.variant.params.get("stalls", 3))
                pitch = p.variant.params.get("pitch", 3.12)
                for i in rng.permutation(stalls):
                    u = (0.5 * (stalls - 1) - i) * pitch
                    if put("market_vendor", *_local(p, u, -0.09), facing + rng.uniform(-0.18, 0.18), support=p):
                        # The catalog includes the canopy and signs. The open customer aisle
                        # begins just past the produce table at local Y = 1.25 m.
                        for dx, v in ((0, 2.04), (0, 2.55), (-0.7 * u, 2.12), (-1.3 * u, 2.2)):
                            if put("conversing_group", *_local(p, u + dx, v), p.yaw + 0.16, support=p, count=2, style=style):
                                break
                        break
        elif name == "communal_tap_stand" and density:
            # One person approaching the running tap, companions off to the side.
            for u in (0.35, -0.45, 0.8):
                if put("pedestrian_walker", *_local(p, u, 1.32), facing + math.pi + u * 0.5, support=p, style=style):
                    break
            if chance(0.85):
                conversation(p)
        elif name == "refugee_relief_tent_cluster":
            if chance(0.68):
                conversation(p)
        elif name in ("ship_to_shore_gantry_crane", "concrete_quay_bollard_fender") and density:
            # Both aprons face +Y. The crane origin is on the rails, the caisson origin at sea level.
            crane = name == "ship_to_shore_gantry_crane"
            if crane or chance(1.2):
                for hand in (-1, 1):
                    u = hand * rng.uniform(13, 21) if crane else hand * 3.5
                    placed = put(
                        "field_worker", *_local(p, u, -3.1 if crane else 1.4), facing + hand * 0.5,
                        support=p, z=base + (0 if crane else 3 * p.scale),
                    )
                    if placed and not crane:
                        break
        elif name == "military_checkpoint_gatehouse" and density:
            # The raised kerb runs along the east wall of the booth. Face approaching traffic.
            put("guard_personnel", *_local(p, -2.08, -2.0), p.yaw - 0.78, support=p, z=base + 0.16 * p.scale)
        elif name in ("corner_brick_shopfront", "strip_mall_storefront") or p.role in ("shop", "market"):
            if chance(1):
                beside("market_vendor", p, front=True)
            if chance(1.2):
                conversation(p)
        elif name == "pedestrian_plaza_fountain" or p.role in ("square", "plaza"):
            if chance(1.5):
                conversation(p)
        elif p.role in ("gate", "checkpoint") or name == "perimeter_security_watchtower":
            if chance(1.7):
                beside("guard_personnel", p)
        elif p.role == "pasture" or name in (
            "dairy_milking_parlor",
            "livestock_corral_chute",
            "stock_watering_trough_tank",
            "gambrel_red_barn",
            "pole_barn_equipment_shed",
        ):
            if chance(1.26):
                beside("cattle_herd", p, count=int(rng.integers(1, 3)))
            if chance(0.8):
                beside("goat_herd", p, count=2)
            if chance(1):
                beside("field_worker", p)
        elif p.role == "orchard" or name == "orchard_wind_machine_fan":
            if chance(1.05):
                beside("field_worker", p)
            if chance(0.48):
                beside("goat_herd", p, count=2)
        elif name == "commercial_poultry_house":
            if chance(1.2):
                beside("poultry_flock", p, count=int(rng.integers(4, 8)))
            if chance(0.8):
                beside("field_worker", p)
        elif (
            p.asset.category in ("industrial", "machine", "aviation", "rail", "military")
            or p.role in ("work", "machinery", "motor_pool", "workshop")
            or "crane" in name
            or "hangar" in name
        ):
            if chance(0.62 if works or rural else 0.29):
                beside("field_worker", p)
        elif name == "timber_pilings_pier_section" and chance(1):
            flock(p.x, p.y, base + 2.78 * p.scale, facing, "gull")
        elif p.asset.category in ("dwelling", "shelter") or p.role in ("yard", "doorstep"):
            if chance(0.19 if village else 0.08):
                beside("village_dog", p, mode="lying" if rng.random() < 0.76 else "trotting")
            if village and chance(0.22):
                beside("poultry_flock", p, count=int(rng.integers(4, 8)))
            if village and chance(0.12):
                beside("goat_herd", p, count=2)
        if "eave_front_left" in p.variant.anchors and p.variant.params.get("roof_type") != "parapet" and chance(0.11):
            a, b = p.anchor("eave_front_left"), p.anchor("eave_front_right")
            if abs(a.z - b.z) < 0.04 and math.dist(a, b) > 2.2:
                flock((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2 + 0.045, facing)

    for item in zones:
        activity, zone = item if isinstance(item, tuple) else (place_kind, item)
        if zone.building is not None:
            continue
        rng = site.rng("life", activity, zone.ground.x, zone.ground.y)
        if activity == "yard" and village:
            stock = [("village_dog", 1, 1), ("poultry_flock", 4, 7), ("goat_herd", 2, 4)]
        elif activity in ("pasture", "orchard", "farm") or (rural and activity == place_kind):
            stock = [("cattle_herd", 1, 3), ("goat_herd", 2, 4), ("field_worker", 1, 1)]
        elif activity in ("square", "plaza", "market"):
            stock = [("conversing_group", 2, 3)]
        elif activity in ("yard", "workshop", "construction") or (works and activity == place_kind):
            stock = [("field_worker", 1, 1)]
        else:
            continue
        for kind, lo, hi in stock:
            if chance(1):
                params = {"count": int(rng.integers(lo, hi + 1))} if hi > 1 else {}
                for _ in range(8):
                    xy = zone.at(*(rng.uniform(-0.78, 0.78, 2) * [zone.ground.hx, zone.ground.hy]))
                    if put(kind, *xy, zone.yaw + rng.uniform(-0.4, 0.4), zone=zone, **params):
                        break

    if place_kind in ("small_town", "city_edge", "suburban_neighborhood"):
        # On a residential side street the two white bars start 0.9 and
        # 3.0 m beyond the junction mouth (tile_roads.cpp).
        streets = {r["instance_id"]: r for r in site.roads}
        for node in site.junctions:
            if not any(streets[i].get("has_centerline") for i in node.roads):
                continue
            rng = site.rng("life", "crossing", node.x, node.y)
            if not chance(0.85):
                continue
            for i in node.roads:
                road = streets[i]
                if road["road_class"] != "residential" or road.get("sidewalk") != "both":
                    continue
                line = LineString(road["points_xy"])
                mouth = line.intersection(Polygon(node.polygon_xy)).length
                if not 0 < mouth < line.length - 5:
                    continue
                if math.dist(line.coords[-1], (node.x, node.y)) < 1:
                    line = line.reverse()
                a, b = line.interpolate(mouth), line.interpolate(mouth + 2)
                yaw = math.atan2(b.y - a.y, b.x - a.x) + _HALF_PI * rng.choice([-1, 1])
                dx, dy = rotate(rng.uniform(-1.8, 1.8), 0, yaw)
                x, y = b.x + dx, b.y + dy
                # Ignore the pavement reservation only, keeping parked cars and other pedestrians clear.
                if any(beyond(q.box, x, y) < 1.4 for q in site.placements):
                    continue
                if put("pedestrian_walker", x, y, yaw, style=style, z=terrain.elevation(x, y) + 0.04):
                    break

    for road in site.roads:
        road_class = road["road_class"]
        # Airfields also use road strips for pavement pours and threshold markings.
        if road_class in ("motorway", "trunk", "runway", "taxiway", "rail") or road.get("material") == "edge_paint":
            continue
        if ("airfield" in place_kind or "airbase" in place_kind) and "road_tint" in road:
            continue
        path = road_class in _PATHS
        line = LineString(road["points_xy"])
        if line.length < 3:
            continue
        rng = site.rng("life", "street", road["instance_id"])
        busy = not path and (village and not rural or road_class == "secondary")
        intervals = math.ceil(line.length / (9 if busy else 15))
        for i in range(intervals):
            if not chance(0.55 if works or rural else 1.65 if busy else 1):
                continue
            s = line.length * (i + rng.uniform(0.2, 0.8)) / intervals
            if any(span["s0"] - 2 < s < span["s1"] + 2 for span in road.get("spans", ())):
                continue
            a, b = line.interpolate(max(0, s - 0.6)), line.interpolate(s + 0.6)
            tangent = math.atan2(b.y - a.y, b.x - a.x)
            point = line.interpolate(s)
            yaw = tangent + (math.pi if rng.random() < 0.5 else 0)
            side = rng.choice([-1, 1])
            # Prefer the built sidewalk on a street with slabs on just one side.
            sides = [(sign, _sidewalk(road, sign, s)) for sign in (side, -side)]
            for sign, walk in sorted(sides, key=lambda pair: not pair[1]):
                offset = 0.12 if path else road["width_m"] / 2 + (2.1 if walk else 0.98)
                dx, dy = rotate(0, sign * offset, tangent)
                if put("pedestrian_walker", point.x + dx, point.y + dy, yaw, path=True, style=style):
                    if walk or path and road.get("surface") == "draped":
                        site.placements[-1].lift = 0.076 if walk else 0.018
                    break

    for x, y, z, yaw in _wire_midpoints(site):
        rng = site.rng("life", "line", x, y)
        if chance(0.43):
            flock(x, y, z, yaw, "crow")
    # Use the waterfront, market or farm as the feeding ground for one airborne flock.
    for p in sources:
        if (
            p.asset.category in ("marine", "farm")
            or p.role == "market"
            or p.variant.asset == "street_market_canopy_stall"
        ):
            rng = site.rng("life", "sky", p.x, p.y)
            if chance(0.52):
                height = max(16, p.asset.height * p.scale + 8)
                if put(
                    "birds_flock",
                    p.x,
                    p.y,
                    rng.uniform(0, math.tau),
                    z=terrain.elevation(p.x, p.y) + height,
                    mode="soaring",
                    species="gull" if p.asset.category == "marine" else "crow",
                    count=int(rng.integers(3, 6)),
                ):
                    break
    return {
        "people": totals["person"],
        "animals": totals["animal"],
        "placements": sum(counts.values()),
        "assets": dict(sorted(counts.items())),
    }
