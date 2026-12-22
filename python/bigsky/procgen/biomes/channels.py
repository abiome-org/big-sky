"""Features rooted in the bed or spanning the channel, before dry-land recruitment."""

import math
from dataclasses import replace

import numpy as np
from scipy import ndimage

from ..contract import HydroBody, HydroContract, Seat, TreeMix
from ..geometry import Box, fractal_noise, lerp, polyline_nearest, smoothstep
from ..hydrology import FIRST_ID, POND
from ..region import WATER, covered
from ..site import Placement, Site

FLOODED = 0.6  # share of the floor of a swamp that lies under water
WADING = 0.75  # deepest water in metres that a cypress stands in
TANNIN = 0.08  # turbidity of water that leaves have steeped in: clear enough to show the black peat below


def current(site, row, col):
    """Flow direction, or tangent to a smoothed bank where velocity is unknown."""
    if site.hydro and site.hydro.flow is not None:
        u, v = site.hydro.flow[row, col]
        if math.hypot(u, v) > 0.03:
            return math.atan2(v, u)
    t = site.terrain
    x, y = t.x[col], t.y[row]
    view = t.window(x, y, 6)
    wet = t.water_distance[view] < 0
    if wet.sum() < 3:
        return float(t.aspect[row, col])
    _, axes = np.linalg.eigh(np.cov(t.X[view][wet], t.Y[view][wet]))
    return math.atan2(axes[1, 1], axes[0, 1])


def crossing(site: Site, rng):
    """Fit the full railroad, including the track beyond the trestle's declared bounds."""
    t = site.terrain
    wet = t.water_distance < 0
    mid = ndimage.minimum_filter(t.water_distance, size=max(3, round(2 / t.dx)))
    cells = np.flatnonzero(wet & (mid == t.water_distance) & (mid > -8))
    best = None
    for k in rng.permutation(cells)[:200]:
        i, j = np.unravel_index(k, wet.shape)
        x, y = float(t.x[j]), float(t.y[i])
        a = current(site, i, j) + math.pi / 2
        for turn in (0, -0.24, 0.24):
            c, s = math.cos(a + turn), math.sin(a + turn)
            # The plugin has an 18 m opening and 48 m of ballast at each end.
            for scale in (1.0, 0.8):
                box = Box(x, y, 58 * scale, 3.4 * scale, c, s)
                if not site.inside(box, 3) or site.solids.blocked(box, 2):
                    continue
                u = np.r_[-58:-8:1, 9:59:1] * scale
                px, py = x + u * c, y + u * s
                if t.sample(t.water_distance, px, py).min() < 2.6 * scale:
                    continue
                ends = t.elevation(px, py)
                bed = t.dem[i, j]
                stage = site.hydro.surface[i, j] if site.hydro else bed + 0.5
                deck = max(stage + 1.5 * scale, np.median(ends) + 0.12)
                cut = np.abs(ends - deck)
                if deck - bed > 6.6 * scale or cut.max() > 4.5:
                    continue
                cost = cut.mean() + 0.4 * cut.max() + abs(turn) - scale
                if best is None or cost < best[0]:
                    best = cost, box, a + turn, scale, deck, bed
    if best is None:
        return

    _, box, yaw, scale, deck, bed = best
    x, y, c, s = box.x, box.y, box.c, box.s
    # Ballast shoulders meet an embankment. Leave the channel and all three bents on the original bed.
    view = t.window(x, y, box.hx + 14)
    dx, dy = t.X[view] - x, t.Y[view] - y
    u, v = np.abs(dx * c + dy * s), np.abs(dy * c - dx * s)
    z = t.dem[view]
    target = deck - 0.09 * scale
    blend = np.clip(1.8 * np.abs(z - target), 2, 10)
    w = smoothstep(7 * scale, 9 * scale, u) * (1 - smoothstep(box.hx, box.hx + blend, u))
    w *= 1 - smoothstep(2.6 * scale, 2.6 * scale + blend, v)
    z += (target - z) * w * t.inland(view) * smoothstep(0.1, 1.5, t.water_distance[view])
    name = "timber_trestle_bridge_bent"
    variant = site.pool.draw(name, rng, lambda r, k: ({"depth": 8}, {"weathering": 0.74}), size=1)
    variant = replace(variant, footprint=(116, 6.8, 0, 0))
    site.placements.append(Placement(variant, x, y, yaw, scale, "crossing", box, False, lift=float(deck - bed), terrain=t))
    site.solids.add(box, 0.5)
    site.cleared[view] |= (u < box.hx) & (v < box.hy)


def flood(site: Site, rng):
    """Drown the low floor of a tile: one still sheet of dark water, threaded by hummocks and an open slough.

    The slough follows the stream of the tile, or crosses the middle where there is none. The border keeps its ground,
    and a low natural levee holds the water back from it.
    """
    t, hydro = site.terrain, site.hydro or site.terrain.hydro
    x0, y0, x1, y1 = t.bounds
    inward = np.minimum(np.minimum(t.X - x0, x1 - t.X), np.minimum(t.Y - y0, y1 - t.Y))
    core, ring = inward > 12, inward < 6
    stream = t.water_distance < 0
    heading = rng.uniform(0, math.pi)
    if (stream & core).sum() * t.dx * t.dy > 40:
        away = np.maximum(t.water_distance, 0)
        stage = float(np.median((hydro.surface if hydro else t.dem + 0.25)[stream & core]))
    else:
        s = np.linspace(-0.75, 0.75, 60) * max(t.size)
        swing = 0.09 * max(t.size) * np.sin(s / (0.085 * max(t.size)) + rng.uniform(0, 6))
        c, d = math.cos(heading), math.sin(heading)
        away = polyline_nearest(np.column_stack([t.center[0] + s * c - swing * d, t.center[1] + s * d + swing * c]), t.X, t.Y)[0]
        stage = math.inf
    stage = min(stage, float(np.quantile(t.dem[ring], 0.25)))
    # Bays and tongues, so that the margin does not run along the border of the tile.
    ragged = fractal_noise(rng, t.X, t.Y, 24.0, 3, 0.55)
    inner = inward - 7 * smoothstep(-1.3, 1.3, ragged)
    # Mounds of roots and peat, longer than wide, with smaller ones on their backs.
    bend = [7 * fractal_noise(rng, t.X, t.Y, 30.0, 3, 0.6) for _ in range(2)]
    c, d = math.cos(heading), math.sin(heading)
    u, v = (t.X * c + t.Y * d + bend[0]) / 1.7, t.Y * c - t.X * d + bend[1]
    mounds = fractal_noise(rng, u, v, 21.0, 2, 0.5) + 0.4 * fractal_noise(rng, t.X, t.Y, 5.5, 3, 0.55)
    slough = 1 - smoothstep(2.0, 6.5, away + 1.5 * bend[0] / 7)
    mounds -= 2.2 * slough
    terrace = float(np.quantile(t.dem[core], 0.7))
    rise = 0.6 * np.maximum(0, t.dem - terrace)
    floor = core & (rise == 0)
    level = 0.34 * (mounds - np.quantile(mounds[floor], FLOODED))
    ground = stage + np.clip(np.where(level > 0, 0.8 * level, level), -0.95, 0.5) + rise
    weight = smoothstep(3.0, 14.0, inner)
    levee = stage + 0.12 + 0.1 * np.abs(bend[0]) / 7
    held = smoothstep(3.0, 6.0, inner) * (1 - smoothstep(8.0, 14.0, inner)) * smoothstep(1.0, 3.0, away if stream.any() else inward)
    dem = lerp(t.dem, ground, weight)
    dem = np.where(stream & (weight < 0.5), np.minimum(dem, t.dem), lerp(dem, np.maximum(dem, levee), held))
    # Mud fills the old bed where the still water backs up over it.
    dem = np.maximum(dem, lerp(np.minimum(t.dem, dem), stage - 0.95, smoothstep(0, 0.3, weight)))

    wet = (dem < stage - 0.01) & (weight > 0.3)
    surface = np.where(wet, stage, np.nan)
    body, flow, foam = np.where(wet, POND, 0).astype("u1"), np.zeros((*wet.shape, 2)), np.zeros(wet.shape)
    bodies = [HydroBody(FIRST_ID + POND, POND, "pond", TANNIN)]
    if hydro:
        running = np.isfinite(hydro.surface) & (weight < 0.75)
        level = lerp(hydro.surface, stage, smoothstep(0.05, 0.6, weight))
        running &= dem < level - 0.004
        surface, body = np.where(running, level, surface), np.where(running, hydro.body, body).astype("u1")
        calm = (1 - weight) * running
        foam = calm * (0 if hydro.foam is None else hydro.foam)
        flow = calm[..., None] * (0 if hydro.flow is None else hydro.flow)
        bodies += [replace(b, turbidity=TANNIN) for b in hydro.bodies if b.code != POND and (body == b.code).any()]
    t.dem[:] = dem
    t.hydro = site.hydro = HydroContract(surface, body, bodies, flow=flow, foam=foam)
    t.analyze()
    if t.moisture is not None:
        t.moisture = np.maximum(t.moisture, np.where(t.water_distance < 0, 1, np.exp(-t.water_distance / 5)))
    _drown_country(site, rng, stage)


def _drown_country(site: Site, rng, stage: float):
    """The swamp goes on beyond the tile: closed cypress and pine around dark pools, thinning into farmland."""
    if site.region is None or not covered(site.region):
        return
    half, levels = site.terrain.size[0] / 2, []
    for level in site.region.levels:
        axis = np.linspace(-level.half_extent_m, level.half_extent_m, len(level.dem))
        X, Y = np.meshgrid(axis, -axis)
        out = np.maximum(np.abs(X), np.abs(Y)) - half
        patch = fractal_noise(rng, X, Y, 170.0, 4, 0.55)
        low = 1 - smoothstep(4, 12, np.abs(level.dem - stage))
        wood = low * smoothstep(900, 350, out + 160 * patch)
        pool = (fractal_noise(rng, X, Y, 46.0, 4, 0.55) > 0.75) & (wood > 0.5) & (level.dem < stage + 1.2) & (out > 3)
        shade = np.asarray((0.036, 0.050, 0.024, 0.29))
        albedo = level.albedo + (shade - level.albedo) * (0.9 * wood * (level.landcover != WATER))[..., None]
        albedo[pool] = (0.021, 0.022, 0.016, 0.012)
        code = np.where(pool, WATER, level.landcover).astype("u1")
        stems = np.where(code == WATER, 0, np.maximum(level.tree_density, 380 * wood * np.clip(1 + 0.3 * patch, 0.4, 1.5)))
        drowned = replace(level, albedo=albedo.astype("<f4"), landcover=code, tree_density=stems.astype("<f4"))
        drowned.ploughed = getattr(level, "ploughed", None)
        levels.append(drowned)
    mix = [TreeMix("bald_cypress", 0.6, 23.0), TreeMix("loblolly_pine", 0.2, 25.0), TreeMix("sweetgum", 0.2, 20.0)]
    site.region = replace(site.region, levels=levels, tree_mix=mix)


def _level(placement: Placement, limit_deg: float) -> bool:
    """Whether a long object that follows the ground lies nearly flat, and does not stand up from a bank."""
    return placement._axes()[2, 2] > math.cos(math.radians(limit_deg))


def _sunken_logs(site: Site, rng, depth):
    """Trunks that came down across the sloughs and lie half in the water under moss."""
    t = site.terrain
    cells = np.flatnonzero((depth > 0.12) & (depth < 0.8) & (t.inland() == 1))
    count = round(38 * cells.size * t.dx * t.dy / 1e4)
    for k in rng.permutation(cells)[: 12 * count]:
        if not count:
            break
        i, j = np.unravel_index(k, depth.shape)
        x, y, yaw, scale = float(t.x[j]), float(t.y[i]), rng.uniform(-math.pi, math.pi), float(rng.uniform(0.55, 1.1))
        make = lambda r, k: ({"diameter": r.uniform(0.7, 1.0)}, {"moisture": 0.95, "age": r.uniform(0.75, 1.0), "weathering": r.uniform(0.4, 0.8)})
        variant = site.pool.draw("fallen_nurse_log", rng, make, group="sunken", size=4)
        box = Box(x, y, 5.3 * scale, 0.7 * scale, math.cos(yaw), math.sin(yaw))
        if not site.inside(box, 2) or site.solids.blocked(box, 0.4):
            continue
        along = np.linspace(-5, 5, 9) * scale
        ground = t.elevation(x + along * box.c, y + along * box.s)
        stage = float(site.hydro.surface[i, j])
        if ground.max() > stage + 0.12:
            continue
        # A third to a half of the trunk stands out of the water, and the rest may lie in the mud.
        height = stage - float(t.elevation(x, y)) - rng.uniform(0.42, 0.6) * scale
        lift = max(height, 0.01)
        seat = Seat(round(lift - height, 3), 0.2)
        log = Placement(variant, x, y, yaw, scale, "deadwood", box, True, lift=lift, seat=seat, terrain=t)
        if not _level(log, 12):
            continue
        site.placements.append(log)
        site.solids.add(box, 0.2)
        count -= 1


def margins(site: Site, rng, swamp: bool):
    """Flow sorts gravel at the shallow edge. Cypress stands in still water, in clumps around the open sloughs."""
    t = site.terrain
    depth = site.hydro.surface - t.dem if site.hydro else -0.3 * t.water_distance
    flow = site.hydro.flow if site.hydro else None
    speed = np.linalg.norm(flow, axis=-1) if flow is not None else np.zeros_like(depth)
    if swamp:
        _sunken_logs(site, rng, depth)
    shallow = (depth > 0.01) & (depth < (WADING if swamp else 0.42)) & (t.water_distance < 0) & (t.inland() == 1)
    shore = np.flatnonzero(shallow)
    if not len(shore):
        return
    reach = np.count_nonzero((t.water_distance > 0) & (t.water_distance < 2)) * t.dx * t.dy / 2
    for name, count, limit in [
        ("river_cobble_gravel_bar", max(1, round(reach / 400)) if swamp else round(reach / 48), 0.12 if swamp else 0.23),
        ("bald_cypress", round(210 * len(shore) * t.dx * t.dy / 1e4) if swamp else 0, WADING),
    ]:
        tree = name == "bald_cypress"
        cells = shore[depth.flat[shore] < limit]
        if tree:
            clump = fractal_noise(rng, t.X.flat[cells], t.Y.flat[cells], 15.0, 2, 0.5)
            cells = cells[(speed.flat[cells] < 0.95) & (clump + rng.normal(0, 0.5, len(cells)) > -0.7)]
        elif flow is not None:
            running = speed.flat[cells] > 0.05
            cells = cells[running] if running.any() else cells
        for k in rng.permutation(cells)[: count * 30]:
            if not count:
                break
            i, j = np.unravel_index(k, depth.shape)
            x, y = float(t.x[j]), float(t.y[i])
            yaw = rng.uniform(-math.pi, math.pi) if tree else current(site, i, j)
            variant = site.pool.draw(name, rng, lambda r, k: ({}, {"moisture": 0.96, "age": r.uniform(0.6, 1)}), group="shore", size=3)
            # Many slender trunks of middle age between a few old buttressed ones
            scale = float(np.clip(rng.lognormal(math.log(0.62), 0.32), 0.26, 1.12) if tree else rng.uniform(0.44, 0.86) * (0.5 if swamp else 1))
            box = Box(x, y, 1.3 * scale, 1.3 * scale) if tree else site.box(variant, x, y, yaw, scale)
            if not site.inside(box, 2) or site.solids.blocked(box, 1.4):
                continue
            role = "flooded_tree" if tree else "gravel_bar"
            placement = Placement(variant, x, y, yaw, scale, role, box, not tree, seat=Seat(0.08, 0.35), terrain=t)
            if not tree and not _level(placement, 7):
                continue
            if tree:
                site.stems.add(x, y, 3.4 * scale)
            else:
                site.spread(box, 2.2, gravel=0.76)
            site.placements.append(placement)
            site.solids.add(box, 0.25)
            count -= 1
