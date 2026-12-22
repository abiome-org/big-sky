"""A relief camp surveyed around a distribution road, growing by complete shelter blocks."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import shapely
from scipy.ndimage import uniform_filter

from .. import dressing, networks
from ..earthwork import Earthwork
from ..facades import Neighbours, facade_params
from ..geometry import Box, resolve_density
from ..ground import GroundCover
from ..parcels import subdivide_graph
from ..site import Site
from ..streets import StreetPlan, Streets
from .informal import _at, _cistern, _frontage, _pitch, _water_point


def _survey(site, density, extent):
    # The initial intake already needs a clinic, stores and WASH, before later arrivals fill out the grid.
    plan = StreetPlan("planned_camp", density, age=0.42 + 0.58 * density, extent=extent, paved=False)
    try:
        return Streets.grow(site, plan)
    except ValueError as error:
        if "No ground within" not in str(error):
            raise
    # Earthmoving is a last resort after the street survey has tried alternate benches.
    # Grade the gentlest dry terrace, keeping both banks and the outer seam intact.
    t = site.terrain
    half = min(extent or 0.42 * min(t.size), 0.39 * min(t.size))
    centre = t.inland() * (t.water_distance > 4)
    cost = uniform_filter(t.slope + 100 * (1 - centre), size=max(1, round(half / t.dx)))
    x0, y0, x1, y1 = t.bounds
    room = np.minimum.reduce([t.X - x0, x1 - t.X, t.Y - y0, y1 - t.Y])
    idx = np.argmin(cost + 1000 * (room < half + 4))
    xy = float(t.X.flat[idx]), float(t.Y.flat[idx])
    # A single 55 by 33 m block fits a small survey only when its spine is off centre.
    compact = min(t.size) < 100
    if compact:
        xy = t.center
    pad = Box(*xy, half, half)
    t.grade(pad, 8, 0.035)
    t.analyze()
    if compact:
        xy = (xy[0], xy[1] - 15)
    return Streets.grow(site, replace(plan, center=xy, heading=0))


def _perimeter(site, graph):
    # Include the service track outside each block and follow recesses in the surveyed boundary.
    blocks = shapely.union_all([b.polygon for b in graph.blocks])
    rim = blocks.buffer(9.5, join_style="mitre", mitre_limit=1.5).intersection(shapely.box(*site.terrain.bounds).buffer(-1))
    if rim.geom_type != "Polygon":
        rim = rim.convex_hull
    rim = rim.simplify(0.7)
    gate = None
    for edge in graph.edges:
        if edge.u in graph.exits or edge.v in graph.exits:
            hits = shapely.get_coordinates(edge.line.intersection(rim.exterior))
            if len(hits):
                gate = tuple(map(float, hits[0]))
                break
    gates = [(*gate, 8.5)] if gate else []
    networks.build_perimeter(site, rim, "chain_link", gates=gates, height_m=2.1, condition=0.83)
    for trail in shapely.get_parts(rim.buffer(-1.8).boundary):
        if trail.length > 5:
            site.path(trail.coords, 0.85, wear=0.74)
    return gate or graph.center


def _hub(site, plots, gate):
    near = sorted(plots, key=lambda q: math.dist(q.access_point, gate))
    front = sorted(
        plots,
        key=lambda q: (
            q.zone != "hub",
            q.road_class != "tertiary",
            math.dist(q.access_point, gate),
        ),
    )
    _frontage(site, near, "bus_transit_shelter", "reception")
    _frontage(site, near, "solar_flashing_crosswalk_beacon", "crossing", setback=0.2)
    command = _frontage(site, front, "incident_command_tent_hub", "command")
    consumers = [command] if command else []
    for role in ("clinic", "school", "warehouse"):

        def hut(rng, k, role=role):
            params, env = facade_params("quonset_hut", {"width": 8, "depth": 11}, rng, role=role)
            return params | {
                "sign_text": role.upper(),
                "roof_solar": float(role == "clinic"),
            }, env

        model = site.pool.draw("quonset_hut", site.rng(role), hut, group=role)
        p = _frontage(site, front, "quonset_hut", role, variant=model, setback=1.3)
        if p:
            consumers.append(p)
    gen = _frontage(site, front, "backup_diesel_generator_enclosure", "power")
    for name in (
        "stacked_container_bay",
        "intermodal_shipping_container",
        "box_delivery_truck",
    ):
        _frontage(site, front, name, "logistics")
    for plot in front:
        zone = dressing.Zone.open(*_at(plot.access_point, plot.yaw, 0, -5), plot.yaw, 11, 8)
        if not site.solids.blocked(zone.ground):
            dressing.dress(site, zone, dressing.MarketBay())
            break
    for name in ("stacked_wood_pallets", "stacked_produce_sacks"):
        _frontage(site, front, name, "stores")
    for target in (gate, site.camp_center):
        ordered = sorted(front, key=lambda q: math.dist(q.access_point, target))
        lamp = _frontage(site, ordered, "cobra_head_streetlight_pole", "light", turn=math.pi / 2)
        if lamp:
            consumers.append(lamp)
    return gen, consumers


def _services(site, plots, density):
    t = site.terrain
    high = sorted(plots, key=lambda q: (q.zone != "wash", -t.elevation(*q.access_point)))
    taps, tanks = [], []
    for _ in range(max(1, round(len(plots) / 30))):
        order = (
            high
            if not taps
            else sorted(
                plots,
                key=lambda q: -min(math.dist(q.access_point, (p.x, p.y)) for p in taps),
            )
        )
        tap = _water_point(site, order, taps)
        if tap:
            near = sorted(plots, key=lambda q: math.dist(q.access_point, (tap.x, tap.y)))
            if tank := _frontage(site, near, "elevated_water_tank_stand", "header"):
                tanks.append(tank)
    for name in (
        "wildfire_retardant_bladder_pad",
        "bulk_liquid_iso_tank_container",
    ):
        if storage := _frontage(site, high, name, "storage"):
            tanks.append(storage)
    if cistern := _cistern(site, high):
        tanks.append(cistern)
    # Collection and sanitation occupy the downhill end, away from water collection queues.
    low = sorted(
        plots,
        key=lambda q: (
            any(math.dist(q.access_point, (p.x, p.y)) < 24 for p in taps),
            q.zone != "wash",
            t.elevation(*q.access_point),
        ),
    )
    for plot in low:
        zone = dressing.Zone.open(
            *_at(plot.access_point, plot.yaw, 0, -4),
            plot.yaw,
            10,
            7,
            entrance=plot.access_point,
        )
        if not site.solids.blocked(zone.ground):
            dressing.dress(site, zone, dressing.LatrineBlock())
            break
    _frontage(site, low, "portable_site_toilet_bank", "sanitation")
    refuse = _frontage(
        site,
        low,
        "commercial_trash_compactor_corral" if density >= 0.75 else "commercial_front_load_dumpster",
        "refuse",
    )
    if refuse:
        dressing.dress(site, dressing.Zone.around(refuse), dressing.RefusePoint(burns=False))
    return tanks, taps


def _reception_camp(site, plots, gate):
    """In a one- or two-block camp the intake team shares one canvas office with the clinic."""
    front = sorted(plots, key=lambda q: (q.zone != "hub", math.dist(q.access_point, gate)))
    command = _frontage(site, front, "incident_command_tent_hub", "command")
    taps = []
    _water_point(site, front, taps)
    tank = _frontage(site, front, "elevated_water_tank_stand", "header")
    far = sorted(plots, key=lambda q: -math.dist(q.access_point, (taps[0].x, taps[0].y))) if taps else front
    _frontage(site, far, "portable_site_toilet_bank", "sanitation")
    generator = _frontage(site, front, "portable_field_generator", "power")
    return generator, [command] if command else [], [tank] if tank else [], taps


def _families(site, plots, density):
    rng = site.rng("families")
    old = density >= 0.5
    name = "refugee_relief_tent_cluster"

    def tent(r, k):
        params, env = facade_params(name, {"width": 6.1, "depth": 8.4}, r, wealth=0.12, age=density)
        # Ridge tents have a fixed centre flap. Guy stakes, not canvas, set the plot width.
        params.pop("door_position")
        params.update(
            width=r.uniform(3.45, 4.05),
            roof_solar=float(r.random() < 0.22 + 0.2 * density),
            awning_kind="tarp_poles" if old and r.random() < 0.48 else "none",
            roof_tarp_patch=r.choice((0.0, 0.0, 0.0, 0.35, 0.8)),
            roof_weights=float(r.random() < 0.55),
            condition=r.uniform(0.25, 0.91),
        )
        env.update(age=r.uniform(0.12, 0.94), weathering=r.uniform(0.24, 0.93))
        for band in "rgb":
            params[f"roof_{band}"] = params[f"wall_{band}"] * r.uniform(0.86, 1.08)
        return params, env

    models = site.pool.variants(name, tent)
    uses = dict.fromkeys((v.seed for v in models), 0)
    families, fences = [], []
    # Small camps can have the same two surveyed blocks at every density.
    # Leave some pitches vacant until the corresponding families arrive.
    arrivals = site.rng("arrivals")
    for q in plots:
        if q.zone != "shelter" or arrivals.random() > 0.24 + 0.76 * density:
            continue
        b = q.build_box
        least = min(uses.values())
        model = site.pool.prefer([v for v in models if uses[v.seed] == least], (b.x, b.y), rng)
        yaw = q.yaw + rng.normal(0, 0.087 if old else 0.035)
        for u, v in ((0, -0.5), (0.5, 0), (-0.5, 0), (0, 0.9), (0, -1.2)):
            xy = _at((b.x, b.y), q.yaw, u, v)
            p = site.place(name, *xy, yaw, role="shelter", variant=model, gap=0.08)
            if p:
                families.append((q, p))
                uses[model.seed] += 1
                site.spread(p.box, 1.1, wear=0.45, clear=0.1)
                site.path([p.anchor("door")[:2], q.access_point, *q.access_path], 0.98, wear=0.95)
                site.tread(*q.access_point, 1.7, 0.83)
                if old and rng.random() < 0.28 + 0.48 * density:
                    kind = ("thorn_brush", "corrugated_sheet", "mud_wall")[int(rng.integers(3))]
                    fences.append(replace(q, has_wall=True, wall_kind=kind))
                break
    for q, p in families:
        # Cut across open corners to the nearest occupied neighbouring court.
        near = [r for r, _ in families if r.id < q.id and math.dist(r.access_point, q.access_point) < 17]
        if near:
            other = min(near, key=lambda r: math.dist(r.access_point, q.access_point))
            dressing.Dresser(site, dressing.Zone.of(q, p), site.rng("shortcut", q.id)).walk(q.access_point, other.access_point, 0.82)
    networks.build_parcel_walls(site, fences, wealth=0.18)
    return families


def build_humanitarian_camp(site: Site, density="medium", *, extent=None) -> dict:
    density = resolve_density(density)
    site.pool.homes = max(56, site.pool.homes)
    site.pool.prefer = Neighbours(site.placements)
    graph = _survey(site, density, extent)
    site.camp_center = graph.center
    if len(graph.blocks) == 1:
        graph.blocks[0].zone = "shelter"
    plots = subdivide_graph(graph, None, site, site.rng("plots"))
    plots = [p for p in plots if p.build_box and not p.common]
    # On short grids no fourth lane exists for the standard firebreak. Widen the inner
    # cross lane at the hub instead, before earthworks reserve the new right of way.
    if not any(e.road_class == "firebreak" for e in graph.edges):
        cross = [e for e in graph.edges if e.tier == 1 and e.width_m < 4.5]
        if cross:
            lane = min(cross, key=lambda e: e.line.distance(shapely.Point(graph.center)))
            lane.width_m, lane.road_class = 9.0, "firebreak"
    work = Earthwork.build(site, graph, hydro=site.hydro, rain=0.25)
    gate = _perimeter(site, graph)
    fringe = sorted(plots, key=lambda q: -math.dist(q.access_point, graph.center))
    if len(graph.blocks) < 4:
        generator, consumers, tanks, taps = _reception_camp(site, plots, gate)
    else:
        generator, consumers = _hub(site, plots, gate)
        tanks, taps = _services(site, plots, density)
        _pitch(site, fringe)
    if density >= 0.5 and len(graph.blocks) >= 4:
        for tap in taps:
            near = sorted(fringe, key=lambda q: math.dist((tap.x, tap.y), q.access_point))
            _frontage(site, near, "wheat_crop_patch", "garden", setback=5)
    families = _families(site, plots, density)
    if tanks:
        networks.route_water_pipes(site, tanks[:1], tanks[1:])
        networks.route_water_pipes(site, tanks, taps)
    if generator:
        for tap in taps:
            # A light at the queue also marks the nearest water point after dark.
            for side in (1, -1):
                xy = _at((tap.x, tap.y), tap.yaw, 2.2 * side, -0.75)
                base = Box(*xy, 0.18, 0.18)
                if site.inside(base) and not site.solids.blocked(base):
                    site.pole(*xy, 5.5, material="wood", street_lamp=True)
                    site.solids.add(base)
                    consumers.append(xy)
                    break
        networks.route_camp_cables(site, [generator], consumers)
        dressing.dress(site, dressing.Zone.around(generator), dressing.GeneratorFarm())
    networks.route_drains(
        site,
        site.roads,
        wealth=0.32,
        lining="earth",
        crossings=[q.access_point for q in plots],
    )
    networks.add_clotheslines(
        site,
        [p for _, p in families],
        site.rng("laundry"),
        chance=0.25 + 0.48 * density,
    )
    for q, p in families:
        # A table shared by adjacent households goes in the first open patch
        # beside the fly, before individual households set out their stores.
        if p.variant.params["awning_kind"] == "tarp_poles":
            court = dressing.Zone.around(p, front=3, side=3.5, rear=0.5, entrance=q.access_point)
            d = dressing.Dresser(site, court, site.rng("tea", q.id))
            table = d.settle("monobloc_chair_table_set", d.shade, near=q.access_point, scale=3, role="seating", gap=0.25)
            d.trail(table, q.access_point, width=0.8)
        dressing.dress(
            site,
            dressing.Zone.of(q, p),
            dressing.Household(wealth=0.14, cooks_outside=density >= 0.5),
        )
    return {
        "type": "humanitarian_camp",
        "density": density,
        "center": list(graph.center),
        "structures": sum(p.asset.structure for p in site.placements),
        "placements": len(site.placements),
        "parcels": len(plots),
        "blocks": len(graph.blocks),
        "shelters": len(families),
        "taps": len(taps),
        "crossings": len(work.crossings),
        "gate_xy": list(gate),
    }


PRESETS: dict[str, dict] = {
    "humanitarian_camp": {
        "builder": build_humanitarian_camp,
        "climate": "arid",
        "purpose": "camp",
        "ground": GroundCover("clay", grass=0.34, cured=0.85, litter="loam", relief=0.05),
        "ground_biome": "camp_earth",
        "surround_biome": "mediterranean_savanna",
        "default_size": 200.0,
        "description": "Relief tent blocks around a gravel spine, distribution hub, communal taps and sanitation lanes.",
    },
}
