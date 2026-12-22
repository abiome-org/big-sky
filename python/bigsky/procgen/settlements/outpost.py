"""Cabins and seasonal pitches strung along a valley trail."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .. import dressing, networks
from ..catalog.lines import OVERHEAD
from ..earthwork import Earthwork
from ..facades import facade_params
from ..geometry import Box, resample, rotate, smooth_line
from ..ground import GroundCover
from ..site import Site


def _track(site, extent):
    """Reach the flattest dry clearing from a low pass on the opposite edge."""
    t = site.terrain
    cx, cy = t.center
    distance = np.hypot(t.X - cx, t.Y - cy)
    score = abs(distance - 0.67 * extent) + t.slope * 0.9 + 3 * np.maximum(23 - t.water_distance, 0) - 1.5 * site.broad
    k = np.unravel_index(np.argmin(score), score.shape)
    end = float(t.X[k]), float(t.Y[k])
    direction = math.atan2(cy - end[1], cx - end[0])
    _x0, _y0, x1, y1 = t.bounds
    choices = []
    for a in np.linspace(direction - 0.74, direction + 0.74, 27):
        run = 1 / max(abs(math.cos(a)) / (x1 - cx), abs(math.sin(a)) / (y1 - cy))
        p = (cx + run * math.cos(a), cy + run * math.sin(a))
        choices.append(
            (
                t.sample(t.slope, *p) + max(0, 8 - t.sample(t.water_distance, *p)) + 6 * abs(a - direction),
                p,
            )
        )
    start = min(choices)[1]
    route = site.route(start, end, climb=19, turn=1.4, cell=3)
    line = smooth_line(route, step=2.4, sigma=1.6)
    work = Earthwork.build(
        site,
        [
            {
                "points_xy": line,
                "width_m": 3.6,
                "material": "sierra_soil",
                "surface": "ground",
                "road_class": "track",
                "turning": "bulb",
            }
        ],
    )
    return resample(work.roads[0]["points_xy"], 1)


def _footbridge(site, track):
    """Match the span to two firm banks at nearly the same elevation."""
    t = site.terrain
    options = []
    for stream in t.waterways:
        path = resample(stream.points, 1)
        for i in range(3, len(path) - 3, 2):
            x, y = path[i]
            dx, dy = path[i + 3] - path[i - 3]
            angle = math.atan2(dy, dx) + math.pi / 2
            d = np.arange(-7, 7.1, 0.25)
            xs, ys = x + d * math.cos(angle), y + d * math.sin(angle)
            wet = d[t.sample(t.water_distance, xs, ys) < 0.1]
            if len(wet) == 0 or abs(wet).max() > 6:
                continue
            half = max(3.5, (wet[-1] - wet[0]) / 2 + 1.25)
            shift = (wet[-1] + wet[0]) / 2
            x, y = x + shift * math.cos(angle), y + shift * math.sin(angle)
            ends = [(x + k * half * math.cos(angle), y + k * half * math.sin(angle)) for k in (-1, 1)]
            if min(t.sample(t.water_distance, *p) for p in ends) < 0.5:
                continue
            z = [t.elevation(*p) for p in ends]
            if abs(z[0] - z[1]) > 0.9 or t.sample(site.road_distance, x, y) < half + 3:
                continue
            cost = np.linalg.norm(track - (x, y), axis=1).min() + 24 * abs(z[0] - z[1])
            options.append((cost, x, y, angle, ends, half, z))
    for _, x, y, angle, ends, half, z in sorted(options):
        variant = site.pool.variants(
            "park_wooden_footbridge",
            lambda r, i, length=2 * half: ({"length": length}, {}),
            size=1,
            group=f"span-{half}",
        )[0]
        box = site.box(variant, x, y, angle)._replace(hx=half + 0.4)
        if not site.inside(box, 2) or site.solids.blocked(box, 0.6):
            continue
        p = site.place(
            "park_wooden_footbridge",
            x,
            y,
            angle,
            variant=variant,
            role="crossing",
            over=True,
        )
        if p:
            p.pad = p.align = False
            p.lift = sum(z) / 2 - t.elevation(x, y) - 0.12
            p.box = box
            site.solids.add(box)
            site.spread(box, 0.8, clear=0.5)
            foot = min(ends, key=lambda q: np.linalg.norm(track - q, axis=1).min())
            target = track[np.argmin(np.linalg.norm(track - foot, axis=1))]
            trail = site.route(foot, tuple(target), cell=2, turn=0.65)
            site.path(trail, 1.1)
            return


def _cabin_power(site, homes):
    net = networks.route_power_network(site, site.roads, homes[:2], lights=False)
    if 0 not in net.unserved:
        return
    # Deep porches can hide every eave from the roadside poles. In that
    # case a metered post takes the drop just outside the cabin's eaves.
    cabin = homes[0]
    clearance = networks._Clearance(site)
    below = OVERHEAD["service_drop"].below_top_m
    spans = []
    for side in (-1, 1):
        dx, dy = rotate(side * (cabin.box.hx + 1), cabin.box.hy * 0.55, cabin.yaw)
        x, y = cabin.box.x + dx, cabin.box.y + dy
        post = Box(x, y, 0.15, 0.15)
        if not site.inside(post) or site.terrain.sample(site.terrain.water_distance, x, y) < 1:
            continue
        tie = (x, y, site.terrain.elevation(x, y) + 5.5 - below)
        for pole in site.poles:
            if pole.instance_id not in net.poles:
                continue
            top = (pole.x, pole.y, site.terrain.elevation(pole.x, pole.y) + pole.height_m - below)
            run = math.dist(top[:2], tie[:2])
            if 1.5 < run < 38 and clearance.ok(top, tie, "service_drop"):
                spans.append((run, pole.instance_id, post))
    if spans:
        _, pole, post = min(spans)
        meter = site.pole(post.x, post.y, 5.5, equipment=["meter"])
        site.solids.add(post)
        site.span("service_drop", pole, meter, cable_radius_m=0.0065)
        networks.route_camp_cables(site, [(post.x, post.y)], [cabin])


def build_dispersed_outpost(site: Site, density: float, *, extent=None) -> dict:
    t, rng = site.terrain, site.rng("clearings")
    first = len(site.placements)
    extent = extent or min(t.size) * 0.4
    track = _track(site, extent)
    site.camp_center = tuple(track[len(track) * 2 // 3])
    _footbridge(site, track)

    def beside(name, station, setback, role, *, side=1, facing=True, gap=1, spread=12):
        # Walk out along the contour from the track, keeping the door facing the path.
        for attempt in range(56):
            i = int(
                np.clip(
                    station * len(track) + rng.normal(0, spread * (0.2 + attempt / 48)),
                    2,
                    len(track) - 3,
                )
            )
            tangent = track[i + 2] - track[i - 2]
            heading = math.atan2(tangent[1], tangent[0])
            bank = side if attempt < 20 else rng.choice([-1, 1])
            dx, dy = rotate(0, bank * setback * rng.uniform(0.78, 1.28), heading)
            x, y = track[i] + (dx, dy)
            yaw = heading + (math.pi if facing and bank > 0 else 0) + rng.normal(0, 0.18)
            variant = None
            if role == "dwelling" and name != "campsite_tent_firepit_pad":
                variant = site.pool.draw(
                    name,
                    rng,
                    lambda r, k: facade_params(name, None, r, age=r.random()),
                    near=(x, y),
                )
            elif name == "campsite_tent_firepit_pad":
                variant = site.pool.draw(
                    name,
                    rng,
                    lambda r, k: (
                        {"length": r.uniform(8, 9), "width": r.uniform(7, 8)},
                        {"age": r.random()},
                    ),
                )
            if t.sample(t.water_distance, x, y) < max(gap, 2):
                continue
            if site.crosses([(x, y), track[i]], 0.6):
                continue
            p = site.place(
                name,
                x,
                y,
                yaw,
                role=role,
                variant=variant,
                gap=gap,
                max_slope=15,
                rng=rng,
            )
            if p:
                if p.asset.structure or role == "dwelling":
                    t.grade(p.box, 2.8, 0)
                    site.platforms.append(p.box)
                site.spread(p.box, 2.4, wear=0.55, clear=1.4)
                door = p.anchor("door")[:2] if facing else (x, y)
                site.path([door, track[i]], 0.85 if facing else 1.8, 0.85)
                return p
        return None

    beside("trailhead_kiosk_signboard", 0.17, 6, "trailhead")
    pavilion = beside("picnic_table_shelter_pavilion", 0.72, 13, "commons", side=-1, gap=2)
    if pavilion:
        for offset in (0, 4, -4, 8, -8):
            for side in (1, -1):
                dx, dy = rotate(side * (pavilion.box.hx + 8), offset, pavilion.yaw)
                zone = dressing.Zone.open(pavilion.box.x + dx, pavilion.box.y + dy, pavilion.yaw, 10, 10)
                if site.inside(zone.ground) and not site.solids.blocked(zone.ground):
                    dressing.dress(site, zone, dressing.CampKitchen(hearths=2))
                    site.path([zone.way_in, pavilion.anchor("door")[:2]], 1)
                    break
            else:
                continue
            break
    homes = []
    names = (
        "log_cabin",
        "a_frame_cabin",
        "yurt_camp_dwelling",
        "campsite_tent_firepit_pad",
        "yurt_camp_dwelling",
    )
    for i in range(max(4, round(4 + density * extent / 6))):
        where = 0.56 if i == 0 else rng.uniform(0.2, 0.97)
        p = beside(
            names[i % len(names)],
            where,
            15 if i == 0 else rng.uniform(14, 32),
            "dwelling",
            side=(-1) ** i,
            gap=6 - 3 * density,
            spread=22,
        )
        if p:
            homes.append(p)
    if homes:
        _cabin_power(site, homes)
        networks.add_clotheslines(site, homes, site.rng("laundry"), chance=0.86)
    beside("camper_rv_motorhome", 0.38, 7, "parking", facing=False)
    beside("utility_atv_quad", 0.63, 5, "parking", facing=False)
    for p in homes:
        if p.variant.asset == "campsite_tent_firepit_pad":
            dx, dy = rotate(-0.35, 1.35, p.yaw)
            site.scorch(p.x + dx, p.y + dy, 0.9)
            continue
        for side in rng.permutation([-1, 1]):
            dx, dy = rotate(side * (p.box.hx + 5.4), 0, p.yaw)
            pile = site.place(
                "stacked_cordwood_pile",
                p.box.x + dx,
                p.box.y + dy,
                p.yaw + math.pi / 2,
                role="wood",
                gap=0.3,
            )
            if pile:
                site.spread(pile.box, 1, wear=0.5, clear=0.5)
                break
    placed = site.placements[first:]
    return {
        "type": "dispersed_outpost",
        "density": density,
        "center": list(site.camp_center),
        "extent_m": extent,
        "axis_deg": math.degrees(math.atan2(*(track[-1] - track[0])[::-1])),
        "placements": len(placed),
        "structures": sum(p.asset.structure for p in placed),
        "roles": dict(Counter(p.role for p in placed)),
    }


PRESETS: dict[str, dict] = {
    "dispersed_outpost": {
        "builder": build_dispersed_outpost,
        "climate": "montane",
        "purpose": "valley_bench",
        "ground": GroundCover("granitic", grass=0.63, cured=0.35),
        "ground_biome": "montane_conifer",
        "surround_biome": "montane_conifer",
        "default_size": 180,
        "description": "A valley track with timber cabins, yurts, tent clearings and a communal cook site.",
    }
}
