"""Roadside farms and their hinterland, from a dairy valley to the vineyard terraces."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import replace

import numpy as np
import shapely
import shapely.ops
from shapely import LineString, Point, Polygon

from .. import dressing, ecology, networks
from ..biomes import BIOMES
from ..catalog import asset
from ..earthwork import Earthwork
from ..facades import facade_params
from ..geometry import Box, replace_half, resample, resolve_density, rotate, smoothstep
from ..ground import GroundCover
from ..parcels import subdivide_graph
from ..site import Site
from ..streets import StreetPlan, Streets


def _direction(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _farm_lane(site, graph):
    """Reach the fields across the creek. Prefer a short, square crossing with level approaches."""
    t = site.terrain
    if not t.waterways or not any(e.tier < 3 for e in graph.edges) or any(e.crossings for e in graph.edges):
        return None
    roads = shapely.union_all([e.line for e in graph.edges if e.tier < 3])
    bounds = shapely.box(*t.bounds)
    best, lane = math.inf, None
    interior = bounds.buffer(-32)
    for stream in t.waterways:
        path = resample(stream.points, 7)
        for a, mid, b in zip(path, path[1:], path[2:]):
            if not interior.contains(Point(mid)) or t.sample(t.water_distance, *mid) > 0:
                continue
            start = shapely.ops.nearest_points(roads, Point(mid))[0]
            delta = mid - (start.x, start.y)
            run = np.linalg.norm(delta)
            if run < 35 or run > 0.55 * min(t.size):
                continue
            unit = delta / run
            skew = abs(unit @ (b - a)) / max(0.1, np.linalg.norm(b - a))
            if skew > 0.55:
                continue
            end = LineString([mid, mid + unit * sum(t.size)]).intersection(bounds).coords[-1]
            probes = mid + np.array([-24, -12, 12, 24])[:, None] * unit
            z = t.elevation(*probes.T)
            if t.sample(t.water_distance, *probes.T).min() < 1:
                continue
            score = 0.1 * run + 15 * skew + np.ptp(z) + abs(z[1] - z[2]) * 2
            if score < best:
                points = [(start.x, start.y), tuple(mid), end]
                if LineString(points).crosses(roads):
                    continue
                best = score
                lane = {
                    "points_xy": points,
                    "width_m": 4.2 if 2.8 <= stream.width < 8 else 6.6,
                    "road_class": "service",
                    "surface": "ground",
                    "material": "gravel_road",
                    "crossing": "culvert" if stream.width < 2.8 else "bridge",
                }
    return lane


def _divide(site, graph, lane):
    plots = subdivide_graph(graph, None, site, site.rng("rural"))
    if not lane:
        return plots
    # A later road severs existing holdings. Give each new piece a gate onto that lane.
    line = LineString(lane["points_xy"])
    verge = line.buffer(lane["width_m"] / 2 + 2.5)
    out = []
    for lot in plots:
        if not lot.polygon.intersects(verge):
            out.append(lot)
            continue
        for part in shapely.get_parts(lot.polygon.difference(verge)):
            if part.area < 130:
                continue
            if part.distance(Point(lot.access_point)) < 0.1 and lot.build_box and part.contains(Point(lot.build_box.x, lot.build_box.y)):
                out.append(replace(lot, polygon=part))
                continue
            frontier = part.exterior.intersection(verge.boundary.buffer(0.05))
            gate = frontier.interpolate(0.5, normalized=True) if not frontier.is_empty else part.representative_point()
            road = line.interpolate(line.project(gate))
            xy = (gate.x, gate.y)
            out.append(
                replace(
                    lot,
                    id=len(plots) + len(out),
                    polygon=part,
                    use="field",
                    build_box=None,
                    common=False,
                    facing_yaw=_direction(xy, (road.x, road.y)),
                    access_point=xy,
                    access_path=[xy, (road.x, road.y)],
                )
            )
    return out


def _crossing(site, road, span):
    """Seat a single rigid deck on two abutments, keeping the stream bed and stage intact."""
    t = site.terrain
    line = LineString(road["points_xy"])
    mid = (span.s0 + span.s1) / 2
    x, y = line.interpolate(mid).coords[0]
    yaw = _direction(line.interpolate(span.s0).coords[0], line.interpolate(span.s1).coords[0])
    if span.kind == "ford":
        return
    arch = span.kind == "culvert"
    covered = not arch and road["width_m"] < 5 and span.width_m < 9
    if arch:
        name = "corrugated_steel_arch_culvert"
        length, width = 54, 9.2
        opening = float(np.clip(span.width_m + 0.7, 2, 5))
        params, deck = {"span": opening}, 0.1 + 0.643 * opening
    elif covered:
        name = "covered_wooden_bridge"
        length, width = float(np.clip(span.s1 - span.s0, 18, 28)), 5.6
        params, deck = {"length": length}, 0.17
    else:
        name = "steel_truss_highway_bridge"
        length, width = float(np.clip(span.s1 - span.s0, 24, 44)), 9.5
        params, deck = {"length": length}, 0.24
    if span.width_m + 2 > length or min(mid, line.length - mid) < length / 2 + 3:
        return
    v = site.pool.variants(name, lambda r, k: (params, {}), group=str(span.road), size=1)[0]
    # All three plugins build the roadway on local X. The catalog's covered-bridge
    # bounds describe the standalone approach scene rather than the deck.
    v = replace(v, footprint=(length, width, 0, 0))
    bridge = site.place(name, x, y, yaw, variant=v, over=True, role="crossing")
    if not bridge:
        return
    bridge.pad = bridge.align = False
    # The plugin already carries the deck and parapets. The road compiler would build a second pair.
    road["spans"] = [s for s in road["spans"] if s["s0"] != span.s0]
    if not road["spans"]:
        del road["spans"]
    view = t.window(x, y, length / 2 + 20)
    u, v = rotate(t.X[view] - x, t.Y[view] - y, -yaw)
    ends = np.array([-1, 1]) * length / 2
    dx, dy = rotate(ends, 0, yaw)
    level = max(span.water_m + (deck + 0.2 if arch else 1.65), t.elevation(x + dx, y + dy).mean())
    weight = (1 - smoothstep(0, 13, abs(u) - length / 2)) * (1 - smoothstep(width / 2, width / 2 + 4, abs(v)))
    weight *= smoothstep(0.5, 3, t.water_distance[view]) * t.inland(view)
    if arch:
        # Meet the 2% camber of the asphalt at both ends of the prefabricated culvert.
        approach = smoothstep(length / 2 - 2.5, length / 2, abs(u))
        target = level + approach * (0.05 + 0.02 * (3.3 - abs(v)))
    else:
        weight *= smoothstep(length / 2 - 3, length / 2, abs(u))
        target = level
    t.dem[view] += weight * (target - t.dem[view])
    if covered:
        # Cut the shoulder back to expose stone under the siding, stopping
        # short of the wet channel and the roadway behind the abutments.
        under = (1 - smoothstep(length / 2 - 1.3, length / 2 + 0.4, abs(u))) * (1 - smoothstep(3.8, 9, abs(v)))
        bank = np.maximum(span.water_m + 0.18, level - 1.35 + 0.08 * abs(v))
        t.dem[view] -= under * np.maximum(0, t.dem[view] - bank) * t.inland(view)
        site.spread(bridge.box, 2.5, wear=0.94, gravel=0.64, clear=2.8)
    bridge.lift = float(level - deck - t.elevation(x, y))
    # Reserve the full shoulder so roadside utilities stay beyond the parapets.
    site.road_distance[view] = np.minimum(site.road_distance[view], np.maximum(abs(u) - length / 2, abs(v) - width / 2 - 0.6))
    site.cleared[view] |= (abs(u) < length / 2 + 1) & (abs(v) < width / 2 + 1)
    site.solids.add(Box(x, y, length / 2, width / 2, math.cos(yaw), math.sin(yaw)))
    for side in (1, -1):
        for step in np.arange(span.width_m / 2, length / 2 + 6, 1):
            dx, dy = rotate(step * side, width / 2 + 3, yaw)
            if gauge := site.place("stream_gauge_stilling_well", x + dx, y + dy, yaw, max_slope=38):
                gauge.pad = False
                t.grade(gauge.box, 1.5, 0)
                return


def _verges(site):
    t = site.terrain
    bends = []
    for road in site.roads:
        line = LineString(road["points_xy"])
        for s in np.arange(17, line.length - 16, 19):
            a, m, b = (line.interpolate(s + d).coords[0] for d in (-9, 0, 9))
            yaw = _direction(a, b)
            for hand in (1, -1):
                dx, dy = rotate(0, hand * (road["width_m"] / 2 + 1.15), yaw)
                x, y = m[0] + dx, m[1] + dy
                fall = t.elevation(*m) - t.elevation(x + dx, y + dy)
                if fall > 0.6 and t.sample(site.road_distance, x, y) > 0.5:
                    bends.append((fall, x, y, yaw, hand))
    for _, x, y, yaw, hand in sorted(bends, reverse=True):
        angle = yaw + (math.pi if hand < 0 else 0)
        if rail := site.place("w_beam_steel_guardrail_run", x, y, angle, gap=0, max_slope=35):
            rail.align, rail.pad = True, False
            dx, dy = rotate(8.9, 0, angle)
            ex, ey = rotate(14, 0, angle)
            if site.inside(Box(x + ex, y + ey, 0.5, 0.5)):
                site.linear("guard_rail", [(x + dx, y + dy), (x + ex, y + ey)], side="left")
            break


def _long_axis(poly):
    ring = list(poly.minimum_rotated_rectangle.exterior.coords)
    a, b = max(itertools.pairwise(ring), key=lambda edge: math.dist(*edge))
    return _direction(a, b)


def _fit(site, lot, name, role, *, near=None, yaw=None, scale=1.0, params=None):
    """Fit the whole oriented footprint in a parcel, searching outwards from the preferred spot."""
    rng = site.rng("yard", lot.id, name)
    angle = lot.yaw if yaw is None else yaw
    target = near or lot.access_point
    if role == "dwelling":
        # Adjacent farmhouses should not repeat an entrance layout even when their finishes differ.
        used = {
            int(3 * p.variant.params["door_position"])
            for p in site.placements
            if p.role == "dwelling" and "door_position" in p.variant.params and math.dist(target, (p.x, p.y)) < 26
        }
        options = sorted({0, 1, 2} - used)

        def make(r, k):
            params, env = facade_params(name, lot, r, wealth=lot.wealth, age=lot.age)
            if options and int(3 * params["door_position"]) in used:
                params["door_position"] = (options[k % len(options)] + r.uniform(0.15, 0.85)) / 3
            return params, env

        model = site.pool.draw(name, rng, make, near=target, group=str(lot.id), size=6)
    elif params:
        model = site.pool.draw(name, rng, lambda r, k: (dict(params), {}), size=2)
    else:
        model = site.pool.draw(name, rng, size=2)
    width, depth, ox, oy = (v * scale for v in model.footprint)
    room = lot.polygon.buffer(-0.85)
    if room.is_empty or room.area < width * depth:
        return None
    x0, y0, x1, y1 = room.bounds
    step = min(3.0, max(1.3, min(width, depth) * 0.2))
    xs, ys = np.mgrid[x0:x1:step, y0:y1:step]
    shapely.prepare(room)
    valid = shapely.contains_xy(room, xs, ys)
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        dx, dy = rotate(u * width / 2, v * depth / 2, angle)
        valid &= shapely.contains_xy(room, xs + dx, ys + dy)
    x, y = xs[valid], ys[valid]
    score = np.hypot(x - target[0], y - target[1]) + 0.45 * site.terrain.sample(site.terrain.slope, x, y)
    if role == "watering":
        # Both models carry a broad grazed sward. Keep it out of the village and put
        # the well in a low, sheltered part of the pasture, away from the access track.
        t = site.terrain
        away = t.sample(site.road_distance, x, y)
        low = t.elevation(x, y)
        score = 0.12 * score + 2 * low - np.minimum(away, 48)
        score[away < 38] = np.inf
    dx, dy = rotate(ox, oy, angle)
    mobile = name in ("row_crop_farm_tractor", "skid_steer_loader")
    gap = 2.15 if mobile else 0.65
    for i in np.argsort(score, kind="stable")[:120]:
        if not np.isfinite(score[i]):
            break
        cx, cy = float(x[i] - dx), float(y[i] - dy)
        box = site.box(model, cx, cy, angle, scale)
        if site.solids.blocked(box, gap) or not room.contains(Polygon(box.corners())):
            continue
        if role == "irrigation":
            # The rotating truss clears the crop. Reserve only the pivot and drive tower.
            if site.terrain.sample(site.terrain.water_distance, cx, cy) < 3:
                continue
            pivot = site.place(name, cx, cy, angle, variant=model, role=role, over=True)
            if not pivot:
                continue
            pivot.pad, pivot.align = False, True
            site.terrain.grade(box, 2.0)
            for along in (-24, 24):
                u, v = rotate(along, 0, angle)
                support = Box(cx + u, cy + v, 1.8, 2.5, box.c, box.s)
                site.solids.add(support)
                site.spread(support, 1.2, wear=0.83, clear=0.3)
            return pivot
        p = site.place(name, cx, cy, angle, role=role, scale=scale, gap=gap, variant=model, max_slope=19)
        if p:
            p.pad = False
            if role in ("machinery", "fence"):
                p.align = True
            elif p.asset.category != "tree":
                site.terrain.grade(box, 2.0, 0)
                if name == "gambrel_red_barn":
                    # The barn's turf extends to the hay door apron, beyond the building footprint.
                    # Carry fill under the downhill edge, feathering back into the road shoulder.
                    t = site.terrain
                    view = t.window(cx, cy, 24)
                    u, v = rotate(t.X[view] - cx, t.Y[view] - cy, -angle)
                    edge = np.maximum(abs(u + 0.6 * scale) - 9 * scale, abs(v - 1.9 * scale) - 13.5 * scale)
                    fill = np.maximum(t.elevation(cx, cy) - t.dem[view], 0)
                    weight = 1 - smoothstep(0, 1.3 + 1.5 * fill, edge)
                    weight *= smoothstep(0, 0.9, site.road_distance[view]) * smoothstep(0.5, 3, t.water_distance[view])
                    t.dem[view] += weight * fill * t.inland(view)
            if mobile:
                site.spread(box, 3.3, wear=0.94, gravel=0.52, clear=2.4)
            site.spread(box, 2.5, wear=0.65 if role != "fence" else 0.15, clear=0.55)
            return p
    return None


def _street_front(site, plots, vines):
    homes = [p for p in plots if p.build_box and not p.common]
    occupied, buildings = set(), []
    # Put the largest operations on broad frontages before breaking up the remaining land with houses.
    uses = [
        ("community_church_steeple", "civic", "church"),
        ("corner_brick_shopfront", "shop", "shop"),
        ("commercial_glass_greenhouse" if vines else "dairy_milking_parlor", "farmstead", "barn"),
        ("gambrel_red_barn", "farmstead", "barn"),
        ("pole_barn_equipment_shed", "farmstead", "barn"),
    ]
    if not vines:
        uses += [("country_grain_elevator", "farmstead", "barn"), ("commercial_poultry_house", "farmstead", "barn")]
    for name, use, role in uses:
        order = sorted(homes, key=lambda p: (p.use != use, -p.polygon.area))
        for lot in order:
            if lot.id in occupied or (role == "barn" and len(homes) - len(occupied) <= 3):
                continue
            box = lot.build_box
            if p := _fit(site, lot, name, role, near=(box.x, box.y), scale=0.9 if role != "shop" else 1):
                buildings.append((lot, p))
                occupied.add(lot.id)
                break
    houses = ("alpine_timber_chalet", "mediterranean_stone_house", "adobe_pueblo_house") if vines else ("ranch_house", "victorian_gable_house")
    for lot in homes:
        if lot.id in occupied:
            continue
        box = lot.build_box
        first = lot.id % len(houses)
        for name in houses[first:] + houses[:first]:
            if p := _fit(site, lot, name, "dwelling", near=(box.x, box.y)):
                buildings.append((lot, p))
                break
    equipment = {
        "community_church_steeple": ("cemetery_mausoleum_plot",),
        "dairy_milking_parlor": ("silage_bunker_trench", "concrete_stave_silo"),
        "gambrel_red_barn": ("concrete_stave_silo", "row_crop_farm_tractor", "skid_steer_loader"),
        "pole_barn_equipment_shed": ("flatbed_equipment_trailer", "row_crop_farm_tractor", "skid_steer_loader"),
        "country_grain_elevator": ("corrugated_grain_bin_cluster", "grain_auger_wagon"),
        "commercial_glass_greenhouse": ("flatbed_equipment_trailer",),
    }
    for lot, p in buildings:
        door = p.anchor("door")[:2]
        site.path([lot.access_point, door], 2.3 if p.role == "barn" else 1.45, gravel=0.72)
        if p.role == "barn":
            site.spread(p.box, 4.6, wear=0.9, gravel=0.49, clear=3.6)
            site.tread(*door, 5.8, 0.86, gravel=0.61)
        for name in equipment.get(p.variant.asset, ()):
            role = "machinery" if asset(name).align else "outbuilding"
            if name in ("row_crop_farm_tractor", "skid_steer_loader"):
                side = 1 if name == "row_crop_farm_tractor" else -1
                dx, dy = rotate(6 * side, 4, p.yaw)
                target = (door[0] + dx, door[1] + dy)
                machine = _fit(site, lot, name, role, near=target, yaw=p.yaw + math.pi / 2)
                if machine:
                    lane = LineString([(machine.x, machine.y), lot.access_point])
                    site.path(lane.coords, 2.15, wear=0.87, gravel=0.53)
                    for wheel in (-0.89, 0.89):
                        site.path(lane.offset_curve(wheel).coords, 0.48, wear=1, gravel=0.88)
            else:
                _fit(site, lot, name, role, near=door)
        if p.role == "dwelling":
            # A family fruit tree shades the back garden, clear of the service drop.
            rear = max(lot.polygon.exterior.coords, key=lambda point: math.dist(point, lot.access_point))
            tree = "almond_orchard_tree" if vines else "apple_orchard_tree"
            _fit(site, lot, tree, "shade", near=rear, scale=0.86)
            if lot.use == "farmstead":
                _fit(site, lot, "split_rail_ranch_fence", "fence", near=rear)
    return buildings


def _power(site, buildings):
    loads = [p for _, p in buildings]
    grid = networks.route_power_network(site, site.roads, loads, lights=False)
    # The shared router serves homes and shops. Farm and outbuilding categories need their own drops.
    for i, p in enumerate(loads):
        if i in grid.drops or not site.poles:
            continue
        ends = [p.anchor("eave_front_" + side) for side in ("left", "right")]
        distance, _, pole, end = min(
            ((math.dist((q.x, q.y), a[:2]), q.instance_id, q, a) for q in site.poles for a in ends), key=lambda item: item[:2]
        )
        source = pole.instance_id
        if distance > 38:
            # Take the feeder up the drive on an intermediate pole.
            x, y = buildings[i][0].access_point
            if not site.solids.blocked(Box(x, y, 0.2, 0.2)):
                source = site.pole(x, y, 9)
                site.span("lv", pole.instance_id, source)
                site.solids.add(Box(x, y, 0.2, 0.2))
        site.span("service_drop", source, end, cable_radius_m=0.0065)


def _transmission(site, vines):
    """Keep towers away from the hamlet and put the rotor on the highest accessible shoulder."""
    t = site.terrain
    if min(t.size) < 140:
        return
    x0, y0, x1, y1 = t.bounds
    xs, ys = np.mgrid[x0 + 16 : x1 - 15 : 13, y0 + 16 : y1 - 15 : 13]
    z = t.elevation(xs, ys)
    candidates = sorted(zip(z.ravel(), xs.ravel(), ys.ravel()), reverse=True)
    if vines:
        for _, x, y in candidates:
            if turbine := site.place("utility_wind_turbine", x, y, max_slope=18):
                turbine.pad = False
                t.grade(Box(x, y, 5, 5), 2, 0)
                site.tread(x, y, 7, 0.8, gravel=0.7)
                break
    span = min(t.size)
    # Choose both footings before reserving land. Allow for the rotation of either square base.
    model = site.pool.variants("transmission_pylon", lambda r, k: ({"span_m": 0, "bundled": 1}, {}), size=1)[0]
    first = None
    for _, x, y in candidates:
        if math.dist(t.center, (x, y)) < 0.43 * span:
            continue
        if t.sample(t.water_distance, x, y) < 12 or t.sample(t.slope, x, y) > 14:
            continue
        if site.solids.blocked(Box(x, y, 10, 10), 2):
            continue
        if first is None:
            first = (x, y)
            continue
        if not 0.45 * span < math.dist(first, (x, y)) < 0.8 * span:
            continue
        yaw = _direction(first, (x, y))
        pair = [site.place("transmission_pylon", *xy, yaw, variant=model, max_slope=30) for xy in (first, (x, y))]
        if not all(pair):
            return
        for p in pair:
            p.pad = False
            t.grade(Box(p.x, p.y, 4.5, 4.5), 2, 0)
        break
    else:
        return
    # Heights and reaches of the three crossarms of the 30 m double-circuit tower, down to the insulator clamps.
    for arm, height in ((5.74, 15.3), (6.61, 20.4), (5.12, 25.5)):
        for hand in (-1, 1):
            dx, dy = rotate(0, arm * hand, yaw)
            ends = [(p.x + dx, p.y + dy, t.elevation(p.x, p.y) + height - 2.515) for p in pair]
            site.span("hv", *ends, cables=1, cable_radius_m=0.018, sag_m=3.2)


# Centres along and across a pass. The catalog includes the outer leaves, which interlock across patch boundaries.
_SPACING = {
    "cornfield_stalk_patch": (4.0, 3.7),
    "wheat_crop_patch": (4.0, 4.0),
    "lavender_row_strip": (8.0, 3.0),
    "vineyard_trellis_row": (12.35, 2.85),
    "apple_orchard_tree": (6.1, 7.1),
    "almond_orchard_tree": (6.4, 7.4),
    "citrus_grove_tree": (6.0, 7.0),
}


def _sow(site, lot, name, yaw):
    t = site.terrain
    rng = site.rng("crop", lot.id)
    tree = asset(name).category == "tree"
    length, pitch = _SPACING[name]
    x, y = lot.polygon.centroid.coords[0]
    u, v = rotate(*(np.asarray(lot.polygon.exterior.coords) - (x, y)).T, -yaw)
    us, vs = np.mgrid[u.min() + length / 2 : u.max() : length, v.min() + pitch / 2 : v.max() : pitch]
    dx, dy = rotate(us, vs, yaw)
    xs, ys = x + dx, y + dy
    land = lot.polygon.buffer(-4.8 if tree else -1.8)
    shapely.prepare(land)
    keep = shapely.contains_xy(land, xs, ys)
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        du, dv = rotate(0.48 * length * a, 0.45 * pitch * b, yaw)
        keep &= shapely.contains_xy(land, xs + du, ys + dv)
    # Long trellises and the stems in each drill follow a local tangent to the hillside.
    turn = math.pi / 2 if name == "cornfield_stalk_patch" else 0
    width, depth = (pitch, length) if turn else (length, pitch)
    params = {"heads_per_m2": 185} if name == "wheat_crop_patch" else {}
    models = site.pool.variants(
        name, lambda r, k: (params, {"age": 0.25 + 0.13 * k if tree else r.uniform(0.62, 0.86)}),
        group="orchard" if tree else "", size=6 if tree else 2,
    )
    count = 0
    for cx, cy in zip(xs[keep], ys[keep]):
        model = models[rng.integers(len(models))]
        scale, angle = 1.0, yaw + turn
        if tree:
            angle += rng.uniform(-math.pi, math.pi)
            if rng.random() < 0.09:
                continue
            scale = (0.44 + 0.6 * model.env["age"]) * rng.uniform(0.9, 1.09)
            cx, cy = (cx, cy) + rng.normal(0, 0.19, 2)
            model = replace(model, footprint=(2, 2, 0, 0))
        else:
            model = replace(model, footprint=(width - 0.06, depth - 0.06, 0, 0))
        p = site.place(name, cx, cy, angle, variant=model, scale=scale, gap=0, max_slope=25, role="crop")
        if p:
            p.pad, p.align = False, not tree
            count += 1
    if not count:
        return 0
    view = t.window(x, y, max(np.ptp(u), np.ptp(v)) + 1)
    xx, yy = t.X[view], t.Y[view]
    inside = shapely.contains_xy(land, xx, yy)
    across = rotate(xx - x, yy - y, -yaw)[1]
    phase = (across - v.min()) * 2 * math.pi / pitch
    tractor = np.cos(phase)
    if name in ("vineyard_trellis_row", "lavender_row_strip"):
        # Bench the rows across the hillside. Cut on the uphill side and return that soil
        # as fill on the downhill side, tapering out before the uncultivated headland.
        grade = np.tan(np.radians(t.slope[view])) * np.sin(t.aspect[view] - yaw)
        margin = shapely.contains_xy(land.buffer(-1.5), xx, yy)
        change = -np.sin(phase) * np.clip(grade, -0.35, 0.35) * pitch / (2 * math.pi)
        t.dem[view] += change * margin * t.inland(view) * smoothstep(2, 4, t.water_distance[view])
    tilled = (0.31 if tree else 0.64) + 0.16 * tractor + 0.09 * site.broad[view]
    site.wear[view] = np.maximum(site.wear[view], inside * tilled)
    return count


def _fields(site, plots, vines):
    fields = sorted(
        (p for p in plots if not p.common and p.use in ("field", "pasture", "orchard") and p.polygon.area > 420),
        key=lambda p: -p.polygon.area,
    )
    crops = Counter()
    # Broad fields supply the main operations. On smaller holdings keep established
    # orchards, graze steep land and favour moisture-demanding crops on the valley floor.
    main = (
        ("vineyard_trellis_row", "lavender_row_strip", "almond_orchard_tree", "citrus_grove_tree")
        if vines
        else ("wheat_crop_patch", "cornfield_stalk_patch", "pasture", "apple_orchard_tree")
    )
    well = None
    bins = any(p.variant.asset == "corrugated_grain_bin_cluster" for p in site.placements)
    for i, lot in enumerate(fields):
        yaw = _long_axis(lot.polygon)
        center = lot.polygon.centroid.coords[0]
        t = site.terrain
        slope = t.sample(t.slope, *center)
        wet = t.sample(t.wetness, *center)
        if i < len(main):
            crop = main[i]
        elif vines:
            if lot.use == "orchard":
                crop = "citrus_grove_tree" if wet > 0.32 else "almond_orchard_tree"
            else:
                crop = "lavender_row_strip" if wet < 0.22 and t.sample(t.sun, *center) > 0.57 else "vineyard_trellis_row"
        elif lot.use == "orchard":
            crop = "apple_orchard_tree"
        elif slope > 8 or lot.use == "pasture":
            crop = "pasture"
        else:
            crop = "cornfield_stalk_patch" if wet > 0.35 else "wheat_crop_patch"
        if vines and slope > 5:
            # Fit a broad contour rather than turning each row at every ripple in the slope.
            ring = np.asarray(lot.polygon.exterior.coords)
            dx, dy = (ring - center).T
            heights = site.terrain.elevation(*ring.T)
            east, north, _ = np.linalg.lstsq(np.column_stack((dx, dy, np.ones_like(dx))), heights, rcond=None)[0]
            yaw = math.atan2(east, -north)
        if crop == "pasture":
            if crops[crop] and lot.polygon.area < 2400:
                crops[crop] += 1
                continue
            if well is None:
                well = _fit(site, lot, "agricultural_windpump_mill", "watering", near=center, yaw=yaw, scale=0.82)
                if well:
                    trough = _fit(site, lot, "stock_watering_trough_tank", "watering", near=(well.x, well.y), yaw=yaw, scale=0.82)
                    if trough:
                        site.linear("pipe", [(well.x, well.y), (trough.x, trough.y)], material="zinc")
                        site.path([lot.access_point, (trough.x, trough.y)], 0.9, wear=0.71)
            for name in (
                "livestock_corral_chute",
                "barbed_wire_fence_section",
                "hay_bale_stack_covered",
                "round_hay_baler",
                "silage_bunker_trench",
            ):
                role = "fence" if "fence" in name else "machinery" if asset(name).align else "pasture"
                _fit(site, lot, name, role, yaw=yaw)
            _fit(site, lot, "pecan_tree", "shade", near=center, scale=0.75)
            crops[crop] += 1
            continue
        if "tree" in crop:
            _fit(site, lot, "orchard_wind_machine_fan", "orchard", near=center, yaw=yaw)
            sunny = min(lot.polygon.exterior.coords, key=lambda xy: xy[1])
            _fit(site, lot, "apiary_beehive_cluster", "orchard", near=sunny, yaw=yaw)
        elif vines:
            # The retaining wall faces downhill. Its back carries the next terrace.
            _fit(site, lot, "stone_retaining_wall_segment", "fence", yaw=yaw, near=center)
        elif i == 0:
            if slope < 8:
                _fit(site, lot, "center_pivot_irrigation_span", "irrigation", near=center, yaw=yaw, params={"crop_height": 0.0})
            _fit(site, lot, "combine_harvester", "machinery", yaw=yaw)
            _fit(site, lot, "grain_auger_wagon", "machinery", yaw=yaw)
        elif i == 1:
            _fit(site, lot, "self_propelled_crop_sprayer", "machinery", yaw=yaw)
        # Small farmsteads store grain at the headland when the elevator yard is full.
        if not bins and crop in ("wheat_crop_patch", "cornfield_stalk_patch"):
            storage = _fit(site, lot, "corrugated_grain_bin_cluster", "outbuilding", yaw=yaw)
            if storage:
                bins = True
                site.path([lot.access_point, storage.anchor("door")[:2]], 3.4, gravel=0.72)
                site.spread(storage.box, 3.8, wear=0.92, gravel=0.63, clear=2.4)
                site.solids.add(storage.box, 3.5)
        count = _sow(site, lot, crop, yaw)
        if count:
            crops[crop] += count
    return dict(crops)


def _irrigate(site, plots):
    t = site.terrain
    if not t.waterways:
        return
    fields = [p for p in plots if p.use in ("field", "orchard") and not p.common]
    for p in sorted(fields, key=lambda p: t.sample(t.water_distance, *p.polygon.centroid.coords[0])):
        perimeter = resample(p.polygon.exterior.coords, 3)
        dist = t.sample(t.water_distance, *perimeter.T)
        for i in np.argsort(dist, kind="stable"):
            if dist[i] > 20:
                break
            xy = perimeter[i]
            bank = min(
                (shapely.ops.nearest_points(Point(xy), LineString(w.points))[1] for w in t.waterways),
                key=lambda bank: bank.distance(Point(xy)),
            )
            yaw = _direction((bank.x, bank.y), xy)
            dx, dy = rotate(4, 0, yaw)
            x, y = xy - (dx, dy)
            if t.sample(site.road_distance, x, y) < 7:
                continue
            if gate := site.place("irrigation_canal_headgate", x, y, yaw, role="irrigation", gap=0, max_slope=30):
                gate.pad = False
                gate.align = True
                site.linear(
                    "drain",
                    [(bank.x, bank.y), (x - dx, y - dy), (x + dx, y + dy), tuple(perimeter[(i + 4) % len(perimeter)])],
                    lining="earth",
                    flow=0.7,
                    width_m=0.9,
                )
                return


def _traffic(site):
    for road in site.roads:
        if road["road_class"] != "tertiary":
            continue
        line = LineString(road["points_xy"])
        rng = site.rng("traffic", road["instance_id"])
        for s in np.arange(rng.uniform(25, 60), line.length - 12, 83):
            a, b = line.interpolate(s - 4), line.interpolate(s + 4)
            if a.distance(b) < 7.9:
                continue
            yaw = _direction(a.coords[0], b.coords[0]) + (math.pi if rng.random() < 0.5 else 0)
            dx, dy = rotate(0, -road["width_m"] / 4, yaw)
            point = line.interpolate(s)
            x, y = point.x + dx, point.y + dy
            if site.terrain.sample(site.terrain.water_distance, x, y) < 12:
                continue
            model = str(rng.choice(("suburban_vehicle", "compact_hatchback_car")))
            car = site.place(model, x, y, yaw, role="traffic", over=True)
            if car:
                car.align = True
                car.lift += 0.04


def _valley(site: Site, density, extent, vines: bool):
    density = resolve_density(density)
    graph = Streets.grow(site, StreetPlan("ribbon_village", density, extent=extent, paved=True))
    for edge in graph.edges:
        if edge.tier in (1, 2):
            edge.surface, edge.material = "ground", "gravel_road"
    lane = _farm_lane(site, graph)
    works = Earthwork.build(site, [*graph.edges, lane] if lane else graph, rain=0.22 if vines else 0.51)
    roads = {road["instance_id"]: road for road in works.roads}
    for span in works.crossings:
        _crossing(site, roads[span.road], span)
    _verges(site)
    plots = _divide(site, graph, lane)
    approaches = shapely.union_all([
        Polygon(replace_half(p.box, 6).corners()) for p in site.placements if p.role == "crossing"
    ])
    for p in plots:
        if p.common or p.use == "plaza":
            continue
        field = p.use in ("field", "orchard", "pasture")
        if field and p.polygon.area > 420:
            p.has_wall = True
            p.wall_kind = "stone_wall" if vines else ("split_rail" if p.id % 3 else "barbed_wire")
        if len(p.access_path) > 1:
            site.path(p.access_path, 1.75, gravel=0.42)
            if field and len(p.access_path) > 2:
                path = LineString(p.access_path)
                for side in (-0.78, 0.78):
                    for rut in shapely.get_parts(path.offset_curve(side)):
                        if rut.length > 1:
                            site.path(rut.coords, 0.42, wear=0.97, gravel=0.58)
                x0, y0, x1, y1 = path.bounds
                view = site.terrain.window((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + 3)
                site.cleared[view] |= shapely.contains_xy(path.buffer(1.8), site.terrain.X[view], site.terrain.Y[view])
        # Leave an uncultivated strip along field edges for hedgerows, wider on old holdings.
        t = site.terrain
        x0, y0, x1, y1 = p.polygon.bounds
        view = t.window((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + 1)
        inside = p.polygon.buffer(-2.2 - 1.7 * p.age if field else -0.8)
        site.cleared[view] |= shapely.contains_xy(inside, t.X[view], t.Y[view])
    _irrigate(site, plots)
    buildings = _street_front(site, plots, vines)
    _power(site, buildings)
    _transmission(site, vines)
    # Turn fences away from the crossing, leaving a clear maintenance strip
    # around the abutments and room to reach the water from either bank.
    fences = []
    for lot in plots:
        if lot.common or lot.use == "plaza":
            continue
        for piece in shapely.get_parts(lot.polygon.difference(approaches)):
            if piece.geom_type == "Polygon" and piece.area > 10:
                fences.append(replace(lot, polygon=piece))
    networks.build_parcel_walls(site, fences)
    for lot, building in buildings:
        if building.role != "church":
            activity = dressing.Shopfront("produce") if building.role == "shop" else dressing.FarmYard()
            dressing.dress(site, dressing.Zone.of(lot, building), activity)
    for p in site.placements:
        if p.role == "barn" or p.variant.asset in ("plastic_water_tanks_pair", "row_crop_farm_tractor", "skid_steer_loader"):
            site.solids.add(replace_half(p.box, 3.5))
    crops = _fields(site, plots, vines)
    _traffic(site)
    biome = "mediterranean_savanna" if vines else "temperate_broadleaf"
    stand = ecology.grow(site, BIOMES[biome], 65, density=0.25 if vines else 0.42)
    return {
        "structures": len(buildings),
        "parcels": len(plots),
        "crops": crops,
        "crossings": len(works.crossings),
        "woodlots": stand.to_json(),
    }


def build_rural_valley(site: Site, density=0.5, *, extent=None) -> dict:
    return _valley(site, density, extent, False)


def build_vineyard_orchard_valley(site: Site, density=0.5, *, extent=None) -> dict:
    return _valley(site, density, extent, True)


PRESETS: dict[str, dict] = {
    "rural_valley": {
        "builder": build_rural_valley,
        "climate": "temperate",
        "purpose": "rural",
        "default_size": 360,
        "ground": GroundCover("loam", grass=0.83, cured=0.24, relief=0.065),
        "ground_biome": "temperate_broadleaf",
        "surround_biome": "temperate_broadleaf",
        "description": "A dairy and grain valley with a crossroads hamlet, hay meadows and fenced apple orchards.",
    },
    "vineyard_orchard_valley": {
        "builder": build_vineyard_orchard_valley,
        "climate": "mediterranean",
        "purpose": "rural",
        "default_size": 360,
        "ground": GroundCover("clay", grass=0.67, cured=0.69, relief=0.055),
        "ground_biome": "mediterranean_savanna",
        "surround_biome": "mediterranean_savanna",
        "description": "Stone-walled hillside vineyards, lavender strips and irrigated citrus and almond groves.",
    },
}
