"""Street-front development on the surveyed town grid.

A frontage is measured along the gutter and back into the lot. Public sites
can assemble several plots, but a household takes its age, means and access
from one parcel. All distances below are metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.geometry import Point as Dot

from ..biomes import BiomeSpec
from ..catalog import asset
from ..catalog.structures import HOUSES, fitted
from ..contract import JunctionContract
from ..dressing import Shopfront, SuburbanPorch, Zone, dress
from ..earthwork import Earthwork
from ..ecology import grow
from ..facades import Neighbours, facade_params
from ..geometry import Box, CollisionIndex, beyond, resolve_density, rotate, smoothstep
from ..ground import GroundCover
from ..networks import route_power_network
from ..parcels import Parcel, ParcelRule, subdivide_graph
from ..site import Site
from ..streets import (
    Block,
    Frontage,
    StreetEdge,
    StreetGraph,
    StreetNode,
    StreetPlan,
    Streets,
)

_HOUSES = (
    "suburban_craftsman",
    "cape_cod_cottage",
    "colonial_two_story_house",
    "modern_flat_roof_home",
    "spanish_stucco_villa",
    "japanese_machiya_house",
    "weathered_brick_house",
    "suburban_duplex_house",
)
_TREES = (
    "american_elm",
    "london_plane_tree",
    "ginkgo_biloba",
    "honeylocust",
    "northern_red_oak",
    "southern_magnolia",
    "black_cherry",
    "japanese_maple",
)
_LAWN = GroundCover("loam", grass=0.91, cured=0.14, relief=0.025)
_PARK = BiomeSpec(
    "park",
    "valley_bench",
    _LAWN,
    {"american_elm": 1, "northern_red_oak": 2},
    (),
    recruits=110,
    veterans=4,
    storms=0,
    snags=0,
    logs=0,
    rocks_per_ha=0,
)


@dataclass
class _Front:
    road: dict
    x: float
    y: float
    yaw: float
    run: float
    parcel: Parcel | None = None

    @classmethod
    def along(cls, road, line, s, side, parcel=None):
        a, b = (line.interpolate(max(0, s - 3)), line.interpolate(min(line.length, s + 3)))
        yaw = math.atan2(b.y - a.y, b.x - a.x) + (math.pi if side > 0 else 0)
        p = line.interpolate(s)
        dx, dy = rotate(0, -road["width_m"] / 2, yaw)
        return cls(road, p.x + dx, p.y + dy, yaw, min(s, line.length - s), parcel)

    def at(self, u, back):
        dx, dy = rotate(u, -back, self.yaw)
        return self.x + dx, self.y + dy

    def box(self, width, start, end, u=0):
        return Box(*self.at(u, (start + end) / 2), width / 2, (end - start) / 2, math.cos(self.yaw), math.sin(self.yaw))


def _crossroads(site, age, reach, city):
    """A window too small for a complete block shows four street corners."""
    west, south, east, north = site.terrain.bounds
    x, y = site.terrain.center
    nodes = [StreetNode(0, (x, y))]
    edges, blocks = [], []
    for i, tip in enumerate(((east, y), (x, north), (west, y), (x, south))):
        main = i % 2 == 0
        nodes.append(StreetNode(i + 1, tip, "exit"))
        edges.append(
            StreetEdge(
                i,
                0,
                i + 1,
                [(x, y), tip],
                "secondary" if main else "residential",
                (13 if city else 10) if main else 6.4,
                "asphalt_weathered",
                surface="draped",
                sidewalk="both",
                curb="yes",
                has_centerline=main,
                tier=0 if main else 2,
                verge_m=2.8,
                near_m=(0, math.dist((x, y), tip)),
            )
        )
    for i, edge in enumerate(edges):
        other = edges[(i + 1) % 4]

        # A counter-clockwise walk keeps this block on the left of each frontage.
        def point(u, v, angle=i * math.pi / 2):
            dx, dy = rotate(u, v, angle)
            return x + dx, y + dy

        u, v = other.half_row_m, edge.half_row_m
        far = min(reach, edge.length_m - 1, other.length_m - 1)
        if far <= max(u, v) + 5:
            continue
        a, b, c, d = point(u, v), point(far, v), point(far, far), point(u, far)
        fronts = [
            Frontage([a, b], i, edge.road_class, edge.tier, edge.width_m, (u, far)),
            Frontage([d, a], other.id, other.road_class, other.tier, other.width_m, (far, v)),
        ]
        blocks.append(Block(i, Polygon([a, b, c, d]), [i, other.id], fronts, is_fringe=True))
    return StreetGraph(nodes, edges, blocks, [1, 2, 3, 4], (x, y), 0, "town_grid", age, reach, len(blocks) * 4)


def align_exits(site, graph):
    """Meet the regional centreline at the boundary, including oblique exits."""
    west, south, east, north = site.terrain.bounds
    for edge in graph.edges:
        if edge.tier != 0:
            continue
        for node, index in ((edge.u, 0), (edge.v, -1)):
            if node not in graph.exits:
                continue
            x, y = edge.points[index]
            tip = min(((west, y), (east, y), (x, south), (x, north)), key=lambda q: math.dist(q, (x, y)))
            graph.nodes[node].xy = edge.points[index] = tip


def _streets(site, density, extent, district):
    t = site.terrain
    half = min(t.size) / 2
    city = district == "city_edge"
    # Reserve the northern approach for the limited-access road. Stop the
    # suburban survey after one block in depth to leave room for blind ends.
    reach = min(extent or half, 117 if district == "suburban_neighborhood" else 121 if city else half)
    x, y = t.center
    age = 0.64 + 0.36 * density
    if half < 100 or reach < 80:
        graph = _crossroads(site, age, reach, city)
    else:
        center = (x, y - 0.24 * half) if city and half >= 125 else None
        plan = StreetPlan("town_grid", age=age, extent=reach, paved=True, center=center, heading=0)
        graph = Streets.grow(site, plan)
        if district == "suburban_neighborhood" and not any(n.kind == "turning_head" for n in graph.nodes):
            # Survey the cross slope as well when the first grid leaves no room for residential courts.
            try:
                cross = Streets.grow(site, replace(plan, heading=math.pi / 2))
            except ValueError as error:
                if "No ground within" not in str(error):
                    raise
            else:
                if len(cross.blocks) >= 0.7 * len(graph.blocks) and any(n.kind == "turning_head" for n in cross.nodes):
                    graph = cross
    for e in graph.edges:
        if e.tier == 0:
            e.width_m = 13 if city else 10
            e.curb, e.sidewalk = "yes", "both"
        elif e.road_class == "service":
            e.width_m = 4.2
    site.camp_center = graph.center
    align_exits(site, graph)
    Earthwork.build(site, graph, hydro=site.hydro)
    return graph


class _District:
    def __init__(self, site, density, extent, district):
        self.site = site
        self.density = resolve_density(density)
        self.rng = site.rng("district", district)
        self.graph = _streets(site, self.density, extent, district)
        self.roads = list(site.roads)
        self.buildings = []
        self.foundations = np.zeros_like(site.cleared)
        self.traffic = CollisionIndex()
        self.fronts = []
        self.plots = []
        site.pool.prefer = Neighbours(site.placements)
        rule = ParcelRule.for_graph(self.graph)
        lane = replace(rule.lane, width=(18, 25), front=(5, 7))
        plots = subdivide_graph(self.graph, replace(rule, lane=lane), site, site.rng("town", "plots"))
        for i, road in enumerate(self.roads):
            if road.get("curb") != "yes":
                continue
            line = LineString(road["points_xy"])
            for s in np.arange(8, line.length - 7, 3.2):
                for side in (-1, 1):
                    self.fronts.append(_Front.along(road, line, s, side))
            for p in plots:
                if p.frontage_edge != i or p.common:
                    continue
                s = line.project(Dot(p.access_point))
                side = min((-1, 1), key=lambda sign: math.dist(_Front.along(road, line, s, sign).at(0, 3), p.access_point))
                self.plots.append(_Front.along(road, line, s, side, p))
        self.rng.shuffle(self.fronts)
        self.fronts.sort(key=lambda f: math.dist(self.graph.center, f.at(0, 0)))
        self.plots.sort(key=lambda f: -f.parcel.age)

    def vacant(self, f, width, depth):
        lot = f.box(width, 2.85, depth)
        if f.run < width / 2 + 3 or not self.site.inside(lot, 2) or self.site.solids.blocked(lot, 1):
            return False
        # Leave a walk along the other streets too, including behind corner lots.
        t = self.site.terrain
        corners = lot.corners()
        x, y = np.array(corners + [f.at(0, d) for d in (3, depth / 2, depth)]).T
        return (
            t.sample(self.site.road_distance, x, y).min() > 2.05
            and t.sample(t.water_distance, x, y).min() > 2
            and t.sample(t.slope, x, y).max() < 19
        )

    def terrace(self, f, p):
        # A level slab must meet the sidewalk with a short walk or drive.
        # Limit the rise from the street, keeping cut and fill off its crown.
        t, b = self.site.terrain, p.box
        view = t.window(b.x, b.y, math.hypot(b.hx, b.hy) + 7)
        distance = self.site.road_distance[view]
        front = math.dist((b.x, b.y), f.at(0, 0)) - b.hy
        street = t.elevation(*f.at(0, 1.4))
        level = np.clip(t.elevation(b.x, b.y), street - 0.055 * front, street + 0.075 * front)
        outside = beyond(b, t.X[view], t.Y[view])
        core = outside <= math.hypot(t.dx, t.dy) + 0.03
        blend = (1 - smoothstep(0.5, 4.5, outside)) * smoothstep(1.5, 3.3, distance)
        blend *= smoothstep(0.5, 2, t.water_distance[view]) * t.inland(view)
        # Every triangle meeting the slab must share its elevation. Later
        # terraces may soften the bank but cannot move a neighbour's slab.
        # Closely spaced garages and decks share the house platform if
        # their support triangles touch, even when the footprints do not.
        firm = self.foundations[view]
        shared = firm & core
        if shared.any():
            level = np.median(t.dem[view][shared])
        blend[core] = 1
        blend[firm] = 0
        self.foundations[view] |= core
        t.dem[view] += (level - t.dem[view]) * blend
        # Only the surveyed slab is graded. Several plugins also carry
        # remote landscaping that should never enlarge a building pad.
        p.pad = False
        self.site.spread(b, 0.8, wear=0.75, clear=0.35)

    def place(self, f, name, u, back, *, turn=0, scale=1, variant=None, role="", over=False):
        site = self.site
        model = variant or site.pool.draw(name, self.rng, size=5 if asset(name).category == "vehicle" else 1)
        # A row assembled from several plots may wind up well away from the
        # search origin. Check the actual neighbours before handing its plan
        # to the builder, since moving the entrance may mirror the eaves too.
        if role == "dwelling":
            center = f.at(u, back)
            radius = scale * max(model.footprint[:2]) / 2
            adjacent = sorted(
                (gap, int(3 * other.variant.params["door_position"]))
                for other in self.buildings
                if "door_position" in other.variant.params
                if (gap := math.dist(center, (other.box.x, other.box.y)) - radius - max(other.box.hx, other.box.hy)) < 6
            )
            used = [door for _, door in adjacent]
            if int(3 * model.params["door_position"]) in used:
                door = min(range(3), key=lambda k: sum(1 / (i + 1) for i, d in enumerate(used) if d == k))
                model = fitted(replace(model, params={**model.params, "door_position": (0.18, 0.5, 0.82)[door]}))
        _, _, cx, cy = model.footprint
        dx, dy = rotate(cx * scale, cy * scale, turn)
        x, y = f.at(u - dx, back + dy)
        p = site.place(
            name,
            x,
            y,
            f.yaw + turn,
            scale=scale,
            role=role,
            gap=0.25,
            variant=model,
            over=over,
            own_ground=name in ("inground_swimming_pool", "tennis_court_enclosure"),
        )
        if p:
            if over or not p.asset.structure or min(p.box.hx, p.box.hy) < 1.25:
                p.pad = False
            else:
                self.terrace(f, p)
        return p

    def design(self, name, f, role="dwelling"):
        if name not in HOUSES:
            return self.site.pool.draw(name, self.rng, size=1)
        wealth, age = (f.parcel.wealth, f.parcel.age) if f.parcel else (0.65, 0.45)

        def make(rng, k):
            return facade_params(name, None, rng, wealth=wealth, age=age, role=role)

        choices = self.site.pool.variants(name, make, group=f"plot-{len(self.buildings)}", size=6)
        near = f.at(0, 14)
        doors = {
            int(3 * p.variant.params["door_position"])
            for p in self.buildings
            if "door_position" in p.variant.params and math.dist((p.x, p.y), near) < 24
        }
        different = [v for v in choices if int(3 * v.params["door_position"]) not in doors]
        return self.site.pool.prefer(different or choices, near, self.rng)

    def drive(self, f, u, length, car=None):
        start, end = f.at(u, length), f.at(u, 0)
        f.road.setdefault("aprons", []).append([list(start), list(end)])
        lane = f.box(3.1, 0, length, u)
        self.site.spread(lane, 0.5, wear=1, clear=0.25)
        if car:
            p = self.place(f, car, u, length - 3.7, turn=math.pi / 2 + self.rng.uniform(-0.045, 0.045))
            if p:
                p.lift += 0.046
        self.site.solids.add(lane)

    def anchor(self, name, *, near=None, setback=4, scale=1, role="civic", edge=False, drive=False, model=None):
        """Assemble contiguous street frontage for a civic or commercial use."""
        order = sorted(
            self.fronts,
            key=lambda f: (
                math.dist(near or self.graph.center, f.at(0, 0)) * (-1 if edge else 1)
                + (0 if near or f.road["road_class"] == "secondary" else 62)
            ),
        )
        if not order:
            return None, None
        model = model or self.design(name, order[0], role)
        width, depth = (scale * v for v in model.footprint[:2])
        for f in order:
            if not self.vacant(f, width + 1.5, setback + depth + 0.5):
                continue
            p = self.place(f, name, 0, setback + depth / 2, scale=scale, variant=model, role=role)
            if not p:
                continue
            if name in HOUSES or p.asset.category in ("dwelling", "civic") and role in ("civic", "shop"):
                self.buildings.append(p)
            self.site.path([f.at(0, 2), f.at(0, setback + 1)], 1.7, gravel=0.35)
            if drive:
                site_area = f.box(width, 2.75, setback + 0.3)
                self.site.spread(site_area, 0.8, wear=0.99, gravel=0.5, clear=0.35)
                for u in (-width * 0.3, width * 0.3):
                    self.drive(f, u, setback + 0.3, "suburban_vehicle" if setback > 10 and u < 0 else None)
            if role == "shop":
                dress(self.site, Zone.around(p, front=setback - 1), Shopfront(signs=False, handcart=False))
            return p, f
        return None, None

    def vehicle(self, name, *, near=None, alley=False, centre=False):
        width = asset(name).footprint[0]
        choices = []
        for road in self.roads:
            if (road["road_class"] == "service") != alley or centre and road["road_class"] != "secondary":
                continue
            line = LineString(road["points_xy"])
            for s in np.arange(width / 2 + 10, line.length - width / 2 - 9, 5):
                for hand in (-1, 1):
                    f = _Front.along(road, line, s, hand)
                    d = road["width_m"] / 2 if centre or alley else min(2, road["width_m"] / 4)
                    rank = math.dist(near or self.graph.center, f.at(0, -d)) + self.rng.uniform(0, 11)
                    choices.append((rank + (0 if near or road["road_class"] == "secondary" else 80), f, d))
        for _, f, d in sorted(choices, key=lambda v: v[0]):
            box = f.box(width, -d - 1.7, -d + 1.7)
            if self.traffic.blocked(box, 2):
                continue
            p = self.place(f, name, 0, -d, over=True)
            if p:
                self.traffic.add(box)
                p.align = True
                p.lift += 0.04
                return p

    def park(self, school=None):
        court, _ = self.anchor("tennis_court_enclosure", near=school, scale=0.96, role="park")
        near = (court.x, court.y) if court else school
        play, _ = self.anchor("playground_structure", near=near, setback=6, role="park")
        if school:
            self.anchor("baseball_dugout_bleachers", near=school, setback=14, role="park")
        if play:
            self.site.tread(play.x, play.y, 5, 0.8, gravel=0.5)

    def main_street(self):
        for road in self.roads:
            if road["road_class"] != "secondary":
                continue
            line = LineString(road["points_xy"])
            for side in (-1, 1):
                if line.length > 42 and math.dist(line.interpolate(0 if side < 0 else line.length).coords[0], self.graph.center) < 110:
                    f = _Front.along(road, line, 9 if side < 0 else line.length - 9, side)
                    # The signal pole, unlike its arm, stands outside the gutter.
                    p = self.site.place(
                        "cantilever_traffic_signal_mast",
                        *f.at(0, 1.1),
                        f.yaw + math.pi / 2,
                        over=True,
                        variant=self.site.pool.variants("cantilever_traffic_signal_mast", size=1)[0],
                    )
                    if p:
                        p.pad = False
                        self.site.solids.add(f.box(1.2, 0.5, 1.7))
                for s in np.arange(15, line.length - 10, 20):
                    f = _Front.along(road, line, s, side)
                    self.place(f, "ornamental_downtown_lamp_post", 0, 0.95)
                if line.length > 35:
                    f = _Front.along(road, line, line.length - 12, side)
                    self.place(f, "fire_hydrant_curb_assembly", 0, 1.05)
        for name in ("storm_drain_curb_inlet", "steel_bollards_curb_ramp"):
            for f in self.fronts:
                if f.run > 12 and not self.site.solids.blocked(f.box(9, 0.6, 4.5)):
                    p = self.place(f, name, 0, 1.6, over=True)
                    if p:
                        self.site.solids.add(f.box(9, 0.6, 4.5))
                        break

    def finish(self):
        site = self.site
        self.main_street()
        roads = [r for r in self.roads if r["road_class"] in ("residential", "tertiary", "service")]
        route_power_network(site, roads, self.buildings, wealth=0.78, lights=False)
        for pole in site.poles:
            site.solids.add(Box(pole.x, pole.y, 0.35, 0.35))
        # Trunks have to clear the poles and paving. The crowns can
        # overhang a walk, so only the root flare enters the collision index.
        stems = CollisionIndex()
        count = 0
        for f in self.fronts:
            if f.run < 10 or self.rng.random() > 0.48:
                continue
            x, y = f.at(0, 1.03)
            if stems.blocked(Box(x, y, 5, 5)) or site.solids.blocked(Box(x, y, 0.32, 0.32), 0.13):
                continue
            name = _TREES[count % len(_TREES)]
            scale = min(1, self.rng.uniform(7, 11) / asset(name).footprint[0])
            model = site.pool.draw(name, self.rng, group="boulevard", size=1)
            tree = site.place(
                name,
                x,
                y,
                self.rng.uniform(0, math.tau),
                scale=scale,
                variant=replace(model, footprint=(0.7, 0.7, 0, 0)),
                gap=0.12,
                role="street_tree",
            )
            if tree:
                stems.add(Box(x, y, 4, 4))
                count += 1
                site.tread(x, y, 0.7, 0.35)
        park = grow(site, _PARK, years=32, density=0.09, native=0.4, buffer=2)
        return {
            "center": list(self.graph.center),
            "blocks": len(self.graph.blocks),
            "parcels": len(self.plots),
            "turning_heads": sum(n.kind == "turning_head" for n in self.graph.nodes),
            "buildings": len(self.buildings),
            "street_trees": count,
            "park": park.to_json(),
        }

    def homes(self, suburban):
        site, rng = self.site, self.rng
        styles = list(_HOUSES)
        rng.shuffle(styles)
        yards = [
            "inground_swimming_pool",
            "detached_two_car_garage",
            "backyard_wooden_deck_pergola",
            "residential_greenhouse",
            "backyard_garden_shed",
        ]
        built = 0
        # Second-generation houses on side-street gaps and unused shop plots.
        candidates = [f for f in self.plots if f.parcel.use == "dwelling"]
        candidates += [f for f in self.plots if f.parcel.use != "dwelling" and (suburban or f.road["road_class"] != "secondary")]
        for f in candidates:
            if f.run < 9:
                continue
            name = styles[built % len(styles)]
            model = self.design(name, f)
            w, d = model.footprint[:2]
            width = w + 5.9
            setback = rng.uniform(6, 9)
            rear = setback + d
            if not self.vacant(f, width, rear + 1):
                continue
            extra = (
                yards[0]
                if yards and suburban
                else rng.choice(("backyard_garden_shed", "residential_greenhouse", "backyard_wooden_deck_pergola"))
            )
            depth = {"inground_swimming_pool": 12, "detached_two_car_garage": 10, "backyard_wooden_deck_pergola": 7.5}.get(extra, 6)
            yard = self.vacant(f, width, rear + depth)
            p = self.place(f, name, -2, setback + d / 2, variant=model, role="dwelling")
            if not p:
                continue
            built += 1
            self.buildings.append(p)
            drive = w / 2 + 0.5
            garage = yard and extra == "detached_two_car_garage"
            car = rng.choice(("luxury_sedan_car", "suburban_vehicle")) if rng.random() < 0.75 else None
            self.drive(f, drive, rear + 0.3 if garage else setback + d * 0.57, car)
            if yard:
                u = width / 2 - 4.9 if garage else 0
                out = self.place(
                    f, str(extra), u, rear + depth / 2, role="backyard", scale=0.88 if extra == "inground_swimming_pool" else 1
                )
                if out:
                    if extra == "inground_swimming_pool":
                        _excavate(site, out)
                    yards = yards[1:]
                edge = width / 2 - 0.3
                corners = [
                    f.at(-edge, setback + d / 2),
                    f.at(-edge, rear + depth),
                    f.at(edge, rear + depth),
                    f.at(edge, setback + d / 2),
                ]
                gaps = []
                if not garage and rng.random() < 0.55:
                    section = self.place(f, "privacy_wood_fence_section", 0, rear + depth, scale=0.95)
                    if section:
                        middle = math.dist(corners[0], corners[1]) + edge
                        gaps.append((middle - 5.7, middle + 5.7, "missing"))
                site.linear("privacy_wood", corners, height_m=1.8, condition=0.65 + 0.3 * f.parcel.wealth, gaps=gaps)
            if rng.random() < 0.72:
                self.place(f, "boxwood_hedge_section", -w * 0.33, 4.15, scale=rng.uniform(0.72, 1.12))
            dress(site, Zone.around(p, front=setback - 2.7, side=0.9, rear=0.7), SuburbanPorch())
            site.solids.add(f.box(width - 0.4, 3, rear + (depth if yard else 0.5)))
        return built


def _excavate(site, pool):
    # The tile compiler grades prop pads but does not apply plugin cutout
    # volumes. Cut below the coping, and keep the pool rim at finished grade.
    t = site.terrain
    view = t.window(pool.x, pool.y, 8)
    x, y = rotate(t.X[view] - pool.x, t.Y[view] - pool.y, -pool.yaw)
    rim = np.maximum(abs(x) - 5 * pool.scale, abs(y) - 2.5 * pool.scale)
    level = t.elevation(pool.x, pool.y)
    t.dem[view] -= 2.2 * pool.scale * (1 - smoothstep(-0.1, 0.42, rim))
    # The paved surround extends beyond the excavation and the waterline.
    site.spread(pool.box, 0.8, wear=1, gravel=0.65, clear=1.1)
    pool.pad = False
    pool.lift = level - t.elevation(pool.x, pool.y)


def build_suburban_neighborhood(site: Site, density="medium", *, extent=None):
    d = _District(site, density, extent, "suburban_neighborhood")
    d.park()
    for name in ("courtyard_apartment_complex", "three_story_apartment_block"):
        d.anchor(name, role="dwelling", setback=6, drive=True)
    d.anchor("ev_fast_charging_station", edge=True, role="parking", setback=9, drive=True)
    d.homes(True)
    for _ in range(round(2 + 5 * d.density)):
        d.anchor("brick_townhouse_row", role="dwelling", setback=4.5, drive=True)
    d.vehicle("suburban_vehicle")
    return d.finish()


def _greenway(d):
    # Flow leaves the outlet on local +Y. Walkers cross it on the downstream
    # reach, where the truss can seat on undisturbed shoulders on both sides.
    site, t = d.site, d.site.terrain
    for f in reversed(d.fronts):
        if not d.vacant(f, 32, 43):
            continue
        bed = f.box(31, 4, 42)
        view = t.window(bed.x, bed.y, 32)
        firm = d.foundations[view]
        levels = t.dem[view][firm]
        t.grade(bed, 4, 0)
        t.dem[view][firm] = levels
        outlet = d.place(f, "stormwater_detention_outfall", 0, 25, role="drainage", over=True)
        bridge = d.place(f, "pedestrian_footbridge_truss", 0, 9, role="park", over=True)
        if not outlet or not bridge:
            continue
        site.solids.add(bed)
        site.spread(bed, 1, clear=0.4)
        view = t.window(bed.x, bed.y, 28)
        x, y = rotate(t.X[view] - outlet.x, t.Y[view] - outlet.y, -f.yaw)
        cut = (1 - smoothstep(1.7, 7.5, abs(x))) * smoothstep(-6, 0, y) * (1 - smoothstep(17, 21, y))
        stage = t.elevation(outlet.x, outlet.y)
        t.dem[view] -= 1.95 * cut
        outlet.lift = stage - t.elevation(outlet.x, outlet.y)
        bridge.lift = stage - t.elevation(bridge.x, bridge.y)
        for u in (-13, 13):
            site.path([f.at(u, 9), f.at(u, 2)], 1.6, gravel=0.5)
        break


def build_small_town(site: Site, density="medium", *, extent=None):
    d = _District(site, density, extent, "small_town")
    school, _ = d.anchor("elementary_school_wing", setback=8, edge=True, drive=True)
    campus = (school.x, school.y) if school else d.graph.center
    d.anchor("county_courthouse", setback=6)
    d.anchor("municipal_library", setback=5)
    d.anchor("historic_masonry_midrise", scale=0.89, role="shop")
    d.anchor("strip_mall_storefront", role="shop")
    d.anchor("suburban_fire_station", drive=True, setback=8)
    d.anchor("community_church_steeple", setback=6)
    d.anchor("roadside_motel_block", setback=11, drive=True, edge=True)
    d.anchor("gas_station_canopy", setback=7, drive=True, edge=True, role="fuel")
    d.anchor("drive_thru_restaurant", setback=10, drive=True, role="shop")
    d.anchor("brick_townhouse_row", role="dwelling")
    fountain, front = d.anchor("pedestrian_plaza_fountain", setback=9, role="plaza")
    if fountain:
        square = (fountain.x, fountain.y)
        site.spread(front.box(14, 2.8, 17), 1.5, wear=1, gravel=0.6, clear=0.7)
        for name in ("concrete_bandstand_pavilion", "outdoor_cafe_patio_set", "bike_share_dock_station", "concrete_planter_bench_bay"):
            d.anchor(name, near=square, role="plaza")
    d.park(campus)
    d.anchor("municipal_elevated_water_tower", edge=True, role="utility")
    _greenway(d)
    for name in ("stealth_monopine_cell_tower", "pad_mounted_transformer_box", "municipal_manhole_valve_vault"):
        d.anchor(name, edge=True, role="utility")
    d.vehicle("yellow_school_bus", near=campus)
    refuse = d.vehicle("garbage_refuse_truck", alley=True)
    if refuse:
        for u in (1, 2, 3):
            dx, dy = rotate(u, 2.9, refuse.yaw)
            site.place("street_trash_bin_drum", refuse.x + dx, refuse.y + dy, refuse.yaw, gap=0.1)
    for name in (
        "city_transit_bus",
        "police_patrol_cruiser",
        "luxury_sedan_car",
        "suburban_vehicle",
        "utility_bucket_truck",
        "roadwork_barricade_cone_zone",
    ):
        d.vehicle(name)
    for _ in range(round(3 + 8 * d.density)):
        d.anchor("corner_brick_shopfront", role="shop")
    d.anchor("bus_transit_shelter", near=campus, role="bus_stop")
    for name in ("manufactured_mobile_home", "ranch_house", "cape_cod_cottage"):
        d.anchor(name, setback=12, role="dwelling", edge=True, drive=True)
    d.homes(False)
    for _ in range(round(1 + 4 * d.density)):
        d.anchor("brick_townhouse_row", role="dwelling")
    # Older streets take compact cottages in gaps too narrow for row houses.
    for i in range(round(5 + 6 * d.density)):
        d.anchor(("weathered_brick_house", "cape_cod_cottage")[i % 2], setback=6, role="dwelling")
    # Distribute ordinary traffic between the centre and both approaches.
    for road in d.roads:
        if road["road_class"] == "secondary":
            line = LineString(road["points_xy"])
            for station in np.arange(20, line.length - 10, 36):
                near = line.interpolate(station).coords[0]
                d.vehicle(str(d.rng.choice(("compact_hatchback_car", "suburban_vehicle", "luxury_sedan_car"))), near=near)
    return d.finish()


def _collector(d, x, y, datum):
    """Continue the depressed carriageway up to the first crossing street."""
    site, t = d.site, d.site.terrain
    axis = LineString([(x, y - 11), (x, t.bounds[1])])
    crossings = []
    for road in d.roads:
        line = LineString(road["points_xy"])
        hit = axis.intersection(line)
        if not hit.is_empty and isinstance(hit, Dot):
            crossings.append((hit.y, road, line))
    if not crossings:
        return
    bottom, street, line = max(crossings, key=lambda row: row[0])
    run = y - 11 - bottom
    if run < 16:
        return
    # The overpass includes a level road at +13 cm beneath the beams.
    # Cover it with the rising approach up to its mouth at the abutment.
    approach = [(x, bottom), (x, y - 11)]
    ground = t.elevation(x, bottom)
    road = site.add_road(approach, 10, "asphalt_weathered", "residential", verge=2)
    road.update(curb="no", sidewalk="none", has_centerline=True)
    s = t.Y - bottom
    blend = smoothstep(2, 7, s) * (1 - smoothstep(run, run + 2, s)) * (1 - smoothstep(5.5, 12, abs(t.X - x)))
    grade = ground + (datum + 0.105 - ground) * np.clip(s / run, 0, 1)
    t.dem += (grade - t.dem) * blend * t.inland() * smoothstep(0.1, 2, t.water_distance)

    # Cut the existing walk and kerb back at the new mouth. A round trip
    # through the two offsets fillets the inner corners of the T.
    station = line.project(Dot(x, bottom))
    cross = LineString([line.interpolate(max(0, station - 10)), line.interpolate(min(line.length, station + 10))])
    pavement = cross.buffer(street["width_m"] / 2, cap_style="flat")
    branch = LineString([(x, bottom), (x, bottom + 10)]).buffer(5, cap_style="flat")
    ring = pavement.union(branch).buffer(4, quad_segs=4).buffer(-4, quad_segs=4).simplify(0.08)
    outline = [list(point) for point in ring.exterior.coords[:-1]]
    site.junctions.append(JunctionContract(x, bottom, [street["instance_id"], road["instance_id"]], outline))


def _bypass(d):
    """An eastbound toll road crosses the north collector and enters a hillside.

    The overpass includes 62 m of approach either way at +6.75 above
    the underpass. The portal contains 60 m of pavement in front of it.
    Only the intervening stretch needs another carriageway.
    """
    site, t = d.site, d.site.terrain
    west, _, east, north = t.bounds
    if min(t.size) < 300:
        return
    # Survey alternate abutments along the floodplain before fixing the
    # alignment. Both ends need a full carriageway on dry land.
    rows, starts, ends = np.meshgrid(north - np.arange(54, 62), west + np.arange(126, 147, 2), east - np.arange(119, 128))
    dry = np.minimum(t.sample(t.water_distance, starts, rows), t.sample(t.water_distance, ends, rows))
    pick = np.argmax(np.minimum(9, dry) + 0.01 * (ends - starts))
    y, start, end = (float(grid.flat[pick]) for grid in (rows, starts, ends))
    bridge, portal = start - 61, end + 59
    datum = float(t.elevation(bridge, y))
    x, v = t.X, abs(t.Y - y)
    # Put a deck across the floodplain between approaches. The earth
    # stops at the banks and the stream keeps its original bed and stage.
    wet = x[(x > start) & (x < end) & (v < 7) & (t.water_distance < 2)]
    spans = []
    if wet.size:
        lo = max(start, float(wet.min()) - 4)
        hi = min(end, float(wet.max()) + 4)
        spans.append({"kind": "bridge", "s0": lo - start, "s1": hi - start})
    if end > start:
        road = site.add_road([(start, y), (end, y)], 11.8, "asphalt_weathered", "primary", verge=2, spans=spans)
        road.update(curb="no", sidewalk="none", has_centerline=True)

    # Match the measured crossfalls of the two built-in approach slabs.
    # The tunnel plugin includes a 92 m rock cut. Bury its apron at the
    # perimeter while leaving its own crowned asphalt above the fill.
    off = abs(x - bridge)
    high = smoothstep(12, 19, off)
    approach = smoothstep(end + 0.5, end + 2, x)
    road_z = 6.69 - 0.02 * np.minimum(v, 5) - 0.16 * approach
    rise = road_z * high * (1 - smoothstep(9, 25, v))
    if spans:
        rise *= 1 - smoothstep(lo, lo + 3, x) * (1 - smoothstep(hi - 3, hi, x))
    apron = np.maximum(abs(x - portal - 2), v)
    bank = (6.52 + 0.32 * smoothstep(9, 22, v)) * (1 - smoothstep(47, 57, apron))
    level = datum + np.maximum(rise, bank)
    blend = np.maximum(1 - smoothstep(27, 40, v), 1 - smoothstep(47, 56, apron))
    t.dem += (level - t.dem) * blend * t.inland() * smoothstep(0.1, 2, t.water_distance)

    # Carry rock cover up and back from the headwall. The shoulders begin
    # beside the cut, leaving the full approach and the mouth unobstructed.
    behind = x - portal
    shoulder = smoothstep(7, 30, v)
    slope = smoothstep(1, 39, behind + 16 * shoulder)
    width = 49 + 0.45 * np.maximum(behind, 0)
    ridge = slope * (1 - smoothstep(0.44 * width, width, v))
    crest = datum + 28 + 0.09 * behind + 2.2 * site.broad
    t.dem += ridge * np.maximum(0, crest - t.dem) * t.inland() * smoothstep(1, 5, t.water_distance)

    _collector(d, bridge, y, datum)

    def set_at(name, x, y, yaw=0, lift=0):
        p = site.place(name, x, y, yaw, over=True, role="bypass")
        if p:
            p.pad = False
            p.align = False
            p.lift = datum + lift - t.elevation(x, y)

    set_at("concrete_box_girder_span", bridge, y)
    set_at("concrete_tunnel_portal", portal, y, math.pi / 2, 6.54)
    if end > start:
        set_at("overhead_highway_sign_gantry", start + 9, y, -math.pi / 2, 6.68)
        set_at("highway_toll_plaza_booth", end - 8, y, -math.pi / 2, 6.69)
        set_at("roadside_billboard_monopole", start + 16, y + 17, 0.38, float(t.elevation(start + 16, y + 17)) - datum)
        for u in np.arange(start + 9, end - 8, 18):
            # The concrete deck projects half a metre beyond the edge line.
            set_at("highway_sound_barrier_wall", u, y - 6.15, 0, 6.57)
    for box in (Box(bridge, y, 60, 43), Box(portal + 2, y, 46, 46), Box((east + west) / 2, y, (east - west) / 2, 20)):
        site.solids.add(box)
        site.spread(box, 0.6, clear=2)


def _office(d):
    # The wider concrete floorplate leaves a clear service bay on each
    # side of the built-in lift room, condensers and ductwork.
    model = d.site.pool.draw("concrete_brutalist_office", d.rng, size=1)
    model = replace(model, params={**model.params, "width": 40, "depth": 30}, footprint=(41, 34.6, -0.4, 2.2))
    p, _ = d.anchor(model.asset, model=model)
    if not p:
        return
    # 45 cm plinth, 4.3 m lobby, four 3.35 m office floors, roof membrane.
    elevation = d.site.terrain.elevation(p.x, p.y) + 0.45 + 4.3 + 4 * 3.35 + 0.075
    for name, u, v, scale in (
        ("rooftop_hvac_mechanical_penthouse", -12, -6, 0.9),
        ("rooftop_cooling_tower_bank", 13, -6, 0.92),
        ("rooftop_solar_pv_array", -7, 7.5, 0.83),
        ("rooftop_water_tank_wood", 11, 7, 1),
    ):
        dx, dy = rotate(u, v, p.yaw)
        x, y = p.x + dx, p.y + dy
        gear = d.site.place(name, x, y, p.yaw, over=True, scale=scale, role="rooftop")
        if gear:
            gear.lift = elevation - d.site.terrain.elevation(x, y)
            gear.align = gear.pad = False


def build_city_edge(site: Site, density="medium", *, extent=None):
    d = _District(site, density, extent, "city_edge")
    _bypass(d)
    _office(d)
    retail, _ = d.anchor("big_box_retail_store", scale=0.88, setback=9, drive=True, edge=True)
    retail_centre = (retail.x, retail.y) if retail else d.graph.center
    d.anchor("regional_hospital_wing", drive=True, setback=8)
    d.anchor("glass_curtain_office_tower", setback=5)
    d.anchor("multilevel_parking_garage", drive=True, scale=0.9)
    d.anchor("midrise_residential_tower", role="dwelling")
    d.anchor("parking_lot_solar_carport", near=retail_centre, drive=True, role="parking")
    d.anchor("ev_fast_charging_station", near=retail_centre, setback=11, drive=True, role="parking")
    d.anchor("cellular_monopole_tower", edge=True, role="utility")
    tram = d.vehicle("light_rail_tram_car", centre=True)
    if tram:
        # Keep the grooved rail level along the wheelbase even over a crown.
        site.terrain.grade(tram.box, 1.4, 0.035)
    d.vehicle("city_transit_bus")
    for i in range(round(5 + 7 * d.density)):
        d.anchor(
            ("historic_masonry_midrise", "three_story_apartment_block", "brick_townhouse_row")[i % 3],
            role="shop" if i % 3 == 0 else "dwelling",
            scale=0.96,
        )
        d.vehicle(("luxury_sedan_car", "suburban_vehicle")[i % 2])
    for _ in range(round(5 + 6 * d.density)):
        d.anchor("brick_townhouse_row", role="dwelling")
    return d.finish()


def _preset(builder, size, description):
    return {
        "builder": builder,
        "climate": "temperate",
        "purpose": "settlement",
        "ground": _LAWN,
        "ground_biome": "default",
        "surround_biome": "temperate_broadleaf",
        "default_size": size,
        "description": description,
    }


PRESETS: dict[str, dict] = {
    "city_edge": _preset(build_city_edge, 340, "Tram boulevard, hospitals, offices and a toll road through the hills."),
    "small_town": _preset(build_small_town, 336, "County seat with a civic square, Main Street shops and a school campus."),
    "suburban_neighborhood": _preset(
        build_suburban_neighborhood, 336, "Tree-lined residential streets, fenced gardens and neighborhood courts."
    ),
}
