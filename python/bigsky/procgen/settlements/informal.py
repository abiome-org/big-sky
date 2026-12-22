"""A market crossing, inherited house plots and the workshops at the edge of town."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.ndimage import minimum_filter

from .. import dressing, networks
from ..catalog.structures import candidates, fitted
from ..earthwork import Earthwork
from ..facades import Neighbours, facade_params, stand_in
from ..geometry import polyline_nearest, resample, resolve_density, rotate, smoothstep
from ..ground import GroundCover
from ..parcels import subdivide_graph
from ..site import Site
from ..streets import StreetPlan, Streets
from .town import align_exits


def _at(xy, yaw, u, v):
    dx, dy = rotate(u, v, yaw)
    return xy[0] + dx, xy[1] + dy


def _frontage(site, plots, name, role, *, setback=0.6, variant=None, scale=1.0, turn=0.0):
    """Acquire a run of neighbouring frontages for a use too large for one family plot."""
    rng = site.rng(name, role, len(site.placements))
    model = variant or site.pool.draw(name, rng)
    w, d, cx, cy = model.footprint
    depth = scale * (abs(d * math.cos(turn)) + abs(w * math.sin(turn)))
    for plot in plots:
        yaw = plot.yaw + turn
        for extra in (0, 1.6, 3.5):
            middle = _at(plot.access_point, plot.yaw, 0, -depth / 2 - setback - extra)
            xy = _at(middle, yaw, -cx * scale, -cy * scale)
            if site.solids.blocked(site.box(model, *xy, yaw, scale), 0.2):
                continue
            if p := site.place(name, *xy, yaw, variant=model, scale=scale, role=role, gap=0.2):
                site.spread(p.box, 1.2, wear=0.72, clear=0.4)
                site.path([middle, plot.access_point, *plot.access_path], min(2.8, w / 2))
                return p


def _cistern(site, plots):
    # Partly bury paired tanks on a low terrace. The plugin carries a level skirt
    # of bunchgrass for 46 local metres, so avoid ground falling away around the pad.
    t = site.terrain
    name = "poly_rainwater_cistern"
    scale = 0.52
    tank = site.pool.draw(name, site.rng("cistern", len(site.placements)), lambda r, k: ({"height": 4}, {}))
    low = minimum_filter(t.dem, size=1 + 2 * round(46 * scale / min(t.dx, t.dy)))

    def relief(iq):
        i, q = iq
        xy = _at(q.access_point, q.yaw, 0, -3.2)
        return t.elevation(*xy) - t.sample(low, *xy) + 0.025 * i

    order = [q for _, q in sorted(enumerate(plots), key=relief)]
    tank = replace(tank, footprint=(7.2, 4.5, 0, 0.2))
    p = _frontage(site, order, name, "water", variant=tank, scale=scale, setback=2)
    if p:
        view = t.window(p.x, p.y, 46 * scale)
        nearby = (t.X[view] - p.x) ** 2 + (t.Y[view] - p.y) ** 2 <= (46 * scale) ** 2
        drop = t.elevation(p.x, p.y) - t.dem[view][nearby].min()
        # Leave the inspection hatches and at least the top half metre exposed.
        p.lift = -min(1.58, 0.3 + float(drop))
    return p


def _pitch(site, plots):
    # The catalog measures the net. The plugin also draws a 21 by 19 m marked playing surface.
    name = "soccer_goal_pitch_corner"
    model = replace(site.pool.draw(name, site.rng("goal")), footprint=(21, 19, 0, 1.5))
    for scale in (1.0, 0.81):
        for plot in plots:
            for back in (24, 17, 12):
                xy = _at(plot.access_point, plot.yaw, 0, -back)
                box = site.box(model, *xy, plot.yaw, scale)
                if not site.inside(box, 2) or site.solids.blocked(box, 0.8):
                    continue
                p = site.place(
                    name,
                    *xy,
                    plot.yaw,
                    variant=model,
                    scale=scale,
                    gap=0.8,
                    role="pitch",
                    max_slope=6,
                )
                if p:
                    # The asset carries a flat turf sheet. Feather fill into the downhill
                    # side so its corners stay buried without a rectangular cut uphill.
                    t = site.terrain
                    view = t.window(box.x, box.y, 23)
                    radius = np.hypot(t.X[view] - box.x, t.Y[view] - box.y) / scale
                    fall = np.maximum(0, t.elevation(*xy) - 0.045 * scale - t.dem[view])
                    blend = (1 - smoothstep(15, 22, radius)) * smoothstep(0.2, 2, t.water_distance[view])
                    t.dem[view] += blend * t.inland(view) * fall
                    p.pad, p.align = 1.65 * scale, False
                    p.lift = -0.16 * scale
                    for u, v, radius in ((0, 0, 4), (1, 4, 6), (-2, 8, 5), (3, 10, 4)):
                        site.tread(*_at(xy, plot.yaw, u * scale, v * scale), radius * scale, 0.94)
                    site.path([plot.access_point, (box.x, box.y), xy], 1.3)
                    return p


def _water_point(site, plots, existing):
    # The first tap can take a whole rear court when the frontage is already occupied.
    for setback in (4.6,) if existing else (4.6, 6.5, 9.0):
        # The service court needs space outside the crowded central junction.
        for plot in sorted(plots, key=lambda q: math.dist(q.access_point, site.camp_center) < 21):
            xy = _at(plot.access_point, plot.yaw, 0, -setback)
            if any(math.dist(xy, (p.x, p.y)) < 24 for p in existing):
                continue
            zone = dressing.Zone.open(*xy, plot.yaw, 9, 10, entrance=plot.access_point)
            if site.solids.blocked(zone.ground, 0.1):
                continue
            goods = dressing.dress(site, zone, dressing.TapStand())
            if tap := next((p for p in goods if p.role == "tap"), None):
                existing.append(tap)
                return tap


def _outfall(site, plots):
    """Protect the lower bank. On seasonal washes follow the lowest swale instead."""
    t = site.terrain
    wet = t.water_distance.min() < 1

    def low(plot):
        point = plot.access_point
        return t.sample(t.water_distance, *point) if wet else t.elevation(*point)

    banks = sorted(plots, key=low)
    # This model includes both 32 m approaches. A foot crossing uses a smaller bore and track.
    name = "concrete_culvert"
    model = site.pool.draw(name, site.rng("outfall"), lambda r, k: ({"diameter": 2.8, "road_width": 5}, {}))
    # The access point can be lower than every patch behind it. Compare the actual
    # inverts, giving preference to low ground close to a bank on a perennial creek.
    sites = []
    for plot in banks:
        for setback in (12, 19, 26):
            xy = _at(plot.access_point, plot.yaw, 0, -setback)
            yaw = t.sample(t.aspect, *xy) - math.pi / 2
            box = site.box(model, *xy, yaw, 0.28)
            if not site.inside(box, 2) or site.solids.blocked(box, 0.6):
                continue
            inlet = _at(xy, yaw, 0, -1.35)
            cost = t.elevation(*inlet) + (0.1 * t.sample(t.water_distance, *xy) if wet else 0)
            sites.append((cost, xy, yaw, inlet))
    outlet = None
    for _, xy, yaw, inlet in sorted(sites):
        culvert = site.place(name, *xy, yaw, variant=model, scale=0.28, role="outfall", own_ground=True)
        if culvert:
            site.spread(culvert.box, 1, clear=0.5)
            outlet = inlet
            break
    _frontage(site, banks, "flood_sandbag_levee_wall", "flood_defence", turn=math.pi)
    _frontage(
        site,
        sorted(
            banks[: max(12, len(banks) // 2)],
            key=lambda q: -t.sample(t.slope, *q.access_point),
        ),
        "gabion_wire_retaining_wall",
        "retaining_wall",
        scale=0.8,
    )
    return outlet


def _grade_drains(site):
    """Bench each channel to a continuous fall, feathering into the shoulder."""
    t = site.terrain
    for drain in site.linears:
        if drain.kind != "drain":
            continue
        xy = resample(drain.points, 0.75)
        z = t.elevation(*xy.T)
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        # Balance cut and fill between the upstream and downstream envelopes.
        z += 0.006 * run
        profile = 0.5 * (np.minimum.accumulate(z) + np.maximum.accumulate(z[::-1])[::-1]) - 0.006 * run
        lo, hi = xy.min(0), xy.max(0)
        view = t.window(*(0.5 * (lo + hi)), max(hi - lo) / 2 + 5)
        dist, station, _ = polyline_nearest(drain.points, t.X[view], t.Y[view])
        blend = (1 - smoothstep(0.85, 3.1, dist)) * smoothstep(0.5, 2, t.water_distance[view])
        t.dem[view] += blend * t.inland(view) * (np.interp(station, run, profile) - t.dem[view])


def _market(site, plots):
    stall = "street_market_canopy_stall"
    for plot in plots:
        if plot.use not in ("plaza", "market"):
            continue
        zone = dressing.Zone.of(plot)

        def canopy(rng, k, zone=zone):
            params, env = facade_params(stall, {"width": 2 * zone.ground.hx}, rng, role="shop")
            return params | {"stalls": 2, "site_context": 0}, env

        model = site.pool.draw(stall, site.rng("canopy", plot.id), canopy)
        for v in (-1.7, 0, 1.5):
            if site.place(stall, *zone.at(0, v), zone.yaw, variant=model, role="market", gap=0.1):
                break
        dressing.dress(site, zone, dressing.MarketBay())


def _house_design(site, plot, role):
    box = plot.build_box
    name = "corrugated_tin_shack"
    wealth = min(0.68, plot.wealth)
    row = (plot.party_left or plot.party_right) and name in candidates(2 * box.hx, 2 * box.hy, wealth=wealth, role=role, row=True)
    raised = site.terrain.sample(site.terrain.water_distance, box.x, box.y) < 13

    def design(r, k):
        params, env = facade_params(
            name,
            plot,
            r,
            wealth=wealth,
            age=plot.age,
            role=role,
            party_left=row and plot.party_left,
            party_right=row and plot.party_right,
        )
        if role == "shop" and params["stories"] > 2:
            # The trading street carries one dwelling over each storefront.
            storey = (params["eave_height"] - params["foundation_height"]) / params["stories"]
            params["stories"] = 2
            params["eave_height"] -= storey
            params["ridge_height"] -= storey
        if raised:
            extra = 0.56 - params.get("foundation_height", 0.12)
            params["foundation_height"] = 0.56
            for key in ("eave_height", "ridge_height"):
                params[key] += extra
        if role == "shop":
            params.setdefault("sign_text", ("CAFE", "MARKET", "RADIO", "MOTO")[k % 4])
            params["awning_kind"] = ("corrugated_veranda", "tarp_poles", "none")[k % 3]
        return params, env

    return design


def _housing(site, plots, buildings):
    name = "corrugated_tin_shack"
    occupied = []
    for plot in sorted(plots, key=lambda q: q.use != "shop"):
        box = plot.build_box
        if box is None or plot.use == "market":
            continue
        role = {"shop": "shop", "workshop": "workshop"}.get(plot.use, "dwelling")
        rng = site.rng("house", plot.id)
        design = _house_design(site, plot, role)
        # Draw several bids for this exact plot, including its shared walls and any room for a lean-to.
        choices = site.pool.variants(name, design, group=f"lot-{plot.id}", size=6)
        for retreat in (0, 0.55, 1.2, 1.8, 2.45):
            fits = []
            for model in choices:
                xy = _at(stand_in(box, model), plot.yaw, 0, -retreat)
                footprint = site.box(model, *xy, plot.yaw)
                if footprint.hx <= box.hx + 0.22 and not site.solids.blocked(footprint):
                    fits.append(model)
            if not fits:
                continue
            model = site.pool.prefer(fits, (box.x, box.y), rng)
            xy = _at(stand_in(box, model), plot.yaw, 0, -retreat)
            p = site.place(name, *xy, plot.yaw, variant=model, gap=0, role=role, max_slope=23)
            if p:
                buildings.append(p)
                occupied.append((plot, p))
                site.spread(p.box, 0.9, clear=0.35, wear=0.6)
                break
    return occupied


def _entrances(buildings):
    """Stagger doors along a row before connecting wires or wearing paths to the thresholds."""
    homes = [p for p in buildings if "door_position" in p.variant.params]
    neighbours = [[] for p in homes]
    for i, p in enumerate(homes):
        for j, q in enumerate(homes[:i]):
            if math.dist((p.x, p.y), (q.x, q.y)) <= 5.5 + max(p.box.hx, p.box.hy) + max(q.box.hx, q.box.hy):
                neighbours[i].append(j)
                neighbours[j].append(i)
    # Fit the most constrained houses first. Only a sheet house can move the door
    # independently of its plan, so the masonry buildings keep their original handedness.
    pending = {i for i, p in enumerate(homes) if p.variant.asset == "corrugated_tin_shack"}
    placed = {i: int(p.variant.params["door_position"] * 3) for i, p in enumerate(homes) if i not in pending}

    def priority(i):
        return (
            len({placed[j] for j in neighbours[i] if j in placed}),
            len(neighbours[i]),
            -i,
        )

    while pending:
        i = max(pending, key=priority)
        pending.remove(i)
        p = homes[i]
        beside = [placed[j] for j in neighbours[i] if j in placed]
        door = p.variant.params["door_position"]
        third = min(range(3), key=lambda k: (beside.count(k), abs(3 * door - k - 0.5)))
        placed[i] = third
        if third != int(3 * door):
            position = round((third + 0.15 + 0.7 * (3 * door % 1)) / 3, 3)
            p.variant = fitted(replace(p.variant, params=p.variant.params | {"door_position": position}))


def build_informal_settlement(site: Site, density="medium", *, extent=None) -> dict:
    density = resolve_density(density)
    site.pool.homes = max(site.pool.homes, 40)
    site.pool.prefer = Neighbours(site.placements)
    graph = Streets.grow(
        site,
        StreetPlan(
            "organic_informal",
            density,
            age=0.08 + 0.92 * density,
            extent=extent,
            paved=False,
        ),
    )
    site.camp_center = graph.center
    plots = subdivide_graph(graph, None, site, site.rng("plots"))
    align_exits(site, graph)
    work = Earthwork.build(site, graph, hydro=site.hydro, rain=0.72)
    streets = [q for q in plots if not q.common and q.build_box and q.use != "market"]
    if not streets:
        return {"parcels": len(plots), "buildings": 0}
    near = lambda q: math.dist(graph.center, q.access_point)
    main = sorted(streets, key=lambda q: (graph.edge(q.frontage_edge).tier, near(q)))
    edge = sorted(streets, key=lambda q: (q.use != "workshop", -near(q)))
    buildings, tanks, taps = [], [], []
    _market(site, plots)
    # A second trading bay serves people arriving from the edge of the village.
    frontage = sorted(main, key=lambda q: (graph.edge(q.frontage_edge).tier, abs(near(q) - 26)))
    stall = "street_market_canopy_stall"
    canopy = site.pool.draw(stall, site.rng("traders"), lambda r, k: ({"style": "informal", "stalls": 2, "site_context": 0}, {}), group="traders")
    _frontage(site, frontage, stall, "market", variant=canopy, setback=1.2)
    _water_point(site, sorted(streets, key=near), taps)
    outlet = None
    if density >= 0.5:
        outlet = _outfall(site, streets)
        _pitch(
            site,
            sorted(
                edge,
                key=lambda q: site.terrain.sample(site.terrain.slope, *q.access_point),
            ),
        )
        name = "corrugated_tin_shack"

        def shop_design(rng, k):
            params, env = facade_params(name, {"width": 7, "depth": 6}, rng, wealth=0.55, age=0.8, role="shop")
            return params | {"wall_material": "concrete_block", "awning_kind": "corrugated_veranda"}, env

        model = site.pool.draw(name, site.rng("block_shop"), shop_design, group="masonry")
        if shop := _frontage(site, main, name, "shop", variant=model, setback=1.4):
            buildings.append(shop)
        salvage = _frontage(site, edge, "scrap_metal_yard_bale_pile", "salvage")
        if salvage:
            edge.sort(key=lambda q: math.dist(q.access_point, (salvage.x, salvage.y)))
        _frontage(site, edge, "burned_vehicle_shell_wreck", "salvage")
        _frontage(site, edge, "roadside_tire_repair_rack", "work")
        _frontage(site, edge, "commercial_trash_compactor_corral", "refuse")
        _frontage(site, edge, "concrete_rebar_footing_cage", "construction")
        for _ in range(round(len(streets) / 60)):
            _water_point(
                site,
                sorted(
                    streets,
                    key=lambda q: (
                        -min(
                            (math.dist(q.access_point, (p.x, p.y)) for p in taps),
                            default=0,
                        )
                    ),
                ),
                taps,
            )
    _frontage(site, main, "utility_pole_assembly", "supply")
    for tap in taps or [None]:
        supply = sorted(streets, key=lambda q: math.dist((tap.x, tap.y), q.access_point)) if tap else main
        if tank := _cistern(site, supply):
            tanks.append(tank)
    compounds = buildings.copy()
    occupied = _housing(site, streets, buildings)
    _entrances(buildings)
    for plot, p in occupied:
        site.path([p.anchor("door")[:2], plot.access_point, *plot.access_path], 1.05, wear=0.92)
        site.tread(*plot.access_point, 1.55, 0.84)
    busy = [(p.x, p.y) for p in site.placements if p.role in ("tap", "market")]
    parking = [q for q in main if all(math.dist(q.access_point, xy) > 13 for xy in busy)]
    for name in ("suburban_vehicle", "box_delivery_truck", "commuter_motorcycle_parked", "wooden_handcart_barrow"):
        model = site.pool.draw(
            name, site.rng("parking", name),
            lambda r, k, name=name: ({"style": "pickup", "paint_preset": "white"} if name == "suburban_vehicle" else {}, {"weathering": 0.83, "age": 0.78}),
            group="local",
        )
        parked = _frontage(site, parking, name, "parking", setback=0.35, variant=model)
        if parked and name in ("suburban_vehicle", "box_delivery_truck"):
            for side in (-0.78, 0.78):
                site.path([_at((parked.x, parked.y), parked.yaw, u, v + side) for u, v in ((0, 0), (-3, 0.4), (-7, 2.4))], 0.45, 0.98)
    networks.route_power_network(site, site.roads, buildings, wealth=0.25, informal=True)
    networks.build_parcel_walls(site, [q for q, p in occupied], wealth=0.25)
    networks.route_drains(
        site,
        site.roads,
        outlet,
        wealth=0.25,
        lining="concrete" if density >= 0.5 else "earth",
        crossings=[q.access_point for q, p in occupied],
    )
    _grade_drains(site)
    if tanks:
        networks.route_water_pipes(site, tanks, taps)
    networks.add_clotheslines(site, buildings, site.rng("laundry"), chance=0.55)
    for p in compounds:
        if p.role in ("shop", "workshop"):
            dressing.dress(
                site,
                dressing.Zone.around(p),
                dressing.Shopfront() if p.role == "shop" else dressing.Workshop(),
            )
    for plot, p in occupied:
        zone = dressing.Zone.of(plot, p)
        if p.role in ("shop", "workshop"):
            zone = dressing.Zone.around(p, front=2.5, side=1, rear=0.5, entrance=plot.access_point)
            activity = dressing.Shopfront(("produce", "drinks", "general")[plot.id % 3]) if p.role == "shop" else dressing.Workshop()
        else:
            activity = dressing.Household(wealth=plot.wealth)
        dressing.dress(site, zone, activity)
    low = min(
        edge[: max(5, len(edge) // 4)],
        key=lambda q: site.terrain.elevation(*q.access_point),
    )
    dressing.dress(
        site,
        dressing.Zone.open(*_at(low.access_point, low.yaw, 0, -10), low.yaw, 13, 9),
        dressing.RefusePoint(),
    )
    return {
        "type": "informal_settlement",
        "density": density,
        "center": list(graph.center),
        "structures": sum(p.asset.structure for p in site.placements),
        "placements": len(site.placements),
        "parcels": len(plots),
        "buildings": len(buildings),
        "taps": len(taps),
        "crossings": len(work.crossings),
        "puddles": len(work.puddles),
        "shops": sum(p.role == "shop" for p in buildings),
    }


PRESETS: dict[str, dict] = {
    "informal_settlement": {
        "builder": build_informal_settlement,
        "climate": "mediterranean",
        "purpose": "settlement",
        "ground": GroundCover("clay", grass=0.55, cured=0.4, litter="loam", relief=0.06),
        "ground_biome": "informal_settlement",
        "surround_biome": "mediterranean_savanna",
        "default_size": 200.0,
        "description": "A hillside market crossing with sheet and masonry courtyards, communal water and repair yards.",
    },
}
