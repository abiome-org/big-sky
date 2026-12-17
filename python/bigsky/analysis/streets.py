"""Infer street frontage and curbside detail once in project coordinates."""

import hashlib
import math

import numpy as np
from shapely import LineString, Point, Polygon, STRtree, box

from . import spectral


def _frontage(building, roads, streets, plots, trunks, rasters, dark, address):
    """Find an outward-facing bay and a clear approach to a nearby street."""
    shape = Polygon(building["footprint_xy"])
    if shape.is_empty:
        return
    coords = np.array(shape.exterior.coords)
    if not shape.exterior.is_ccw:
        coords = coords[::-1]
    best = math.inf
    for a, b in zip(coords[:-1], coords[1:], strict=True):
        span = np.linalg.norm(b - a)
        if span < 3.2:
            continue
        mid = (a + b) / 2
        axis = (b - a) / span
        for i in sorted(streets.query(Point(mid), predicate="dwithin", distance=42)):
            line = streets.geometries[i]
            q = np.array(line.interpolate(line.project(Point(mid))).coords[0])
            delta = q - mid
            distance = np.linalg.norm(delta)
            facing = np.dot(delta, [axis[1], -axis[0]]) / max(distance, 0.01)
            score = 0.65 * distance + 7 * (1 - facing) - min(16, span) * 0.86
            if address and roads[i].get("name") == address:
                score -= 8
            if facing < 0.55 or score >= best:
                continue
            best = score
            front = mid, axis, span, i
    if not math.isfinite(best):
        return
    mid, axis, span, i = front
    building["front_xy"] = mid.tolist()
    if building["building_use"] != "house" or span < 8:
        return
    # Compare both ends of the facade. Prefer a low-NDVI apron in NAIP.
    # A high crown is not evidence of asphalt, so test the trunk separately.
    road = roads[i]
    street = streets.geometries[i]
    grade = None
    bays = max(3, int(span / 3.1))
    for side in (-1, 1):
        start = mid + axis * (side * span * 0.5 * (1 - 1 / bays))
        target = street.interpolate(street.project(Point(start)))
        delta = np.asarray(target.coords[0]) - start
        dist = np.linalg.norm(delta)
        reach = dist - road["width_m"] / 2
        if not 3.0 < reach < 26:
            continue
        direction = delta / dist
        if np.dot(direction, [axis[1], -axis[0]]) < 0.67:
            continue
        end = start + direction * reach
        lane = LineString([start + direction * 0.3, end])
        if len(plots.query(lane, predicate="intersects")) or len(
            trunks.query(lane, predicate="dwithin", distance=1.75)
        ):
            continue
        samples = np.linspace(start, end, 11)[1:-1] + rasters.project.origin
        signal = spectral.reflectance(list(rasters.files["naip"].sample(samples)), dark)
        green = spectral.ndvi(signal[:, 0], signal[:, 3])
        score = np.mean((green < 0.20) & (spectral.luminance(signal) > 0.05))
        if score >= 1 / 3 and (grade is None or score > grade):
            grade = score
            building["garage_side"] = side
            drive = [start.tolist(), end.tolist()]
    if grade is not None:
        road.setdefault("aprons", []).append(drive)


def _verge(road, sign, line, rasters, dark, bounds):
    """Infer a walk from a continuous, light, low-NDVI strip on that side."""
    offset = line.offset_curve(sign * (road["width_m"] * 0.5 + 2.1)).intersection(bounds)
    for run in getattr(offset, "geoms", [offset]):
        if run.length < 8:
            continue
        samples = np.arange(0, run.length, max(0.6, run.length / 512))
        xy = np.array([run.interpolate(d).coords[0] for d in samples])
        rgbn = spectral.reflectance(list(rasters.files["naip"].sample(xy + rasters.project.origin)), dark)
        path = (spectral.ndvi(rgbn[:, 0], rgbn[:, 3]) < 0.16) & (spectral.luminance(rgbn) > 0.14)
        # Allow short occlusions from tree crowns and parked vehicles.
        n = max(4, round(9 / (samples[1] - samples[0])))
        paved = np.convolve(path, np.ones(n) / n, mode="same") > 0.52
        if not paved.any():
            continue
        for begin, end in np.flatnonzero(np.diff(np.r_[False, paved, False])).reshape(-1, 2):
            if end - begin < n:
                continue
            limits = [line.project(Point(xy[i])) for i in [begin, end - 1]]
            road.setdefault("walk_ranges", []).append([sign, min(limits), max(limits)])


def _furnish(road, plots, aprons, trunks, paved):
    """A clear verge can take a mailbox. Fence short runs on the yard side only."""
    for start, end in road.get("aprons", []):
        inward = np.subtract(start, end)
        inward /= np.linalg.norm(inward)
        across = np.array([-inward[1], inward[0]])
        mailbox = end + inward * 0.78 + across * 2.25
        fence = [end + inward * 3.48 - across * x for x in (1.95, 6.45)]
        obstacles = [(plots, 0.5), (trunks, 0.55), (aprons, 1.75), (paved, 0.36)]
        for key, shape, segment in (
            ("mailboxes", Point(mailbox), [mailbox, mailbox - inward]),
            ("fences", LineString(fence), fence),
        ):
            if not any(len(index.query(shape, predicate="dwithin", distance=d)) for index, d in obstacles):
                road.setdefault(key, []).append([point.tolist() for point in segment])


def streetscape(records, rasters, profile, utilities, observations, landuse):
    """Ground placements share one physical survey and stable IDs across seams."""
    roads = [r for r in records["roads"] if r["road_class"] == "residential" and r["width_m"] >= 5]
    if not roads:
        return []
    streets = STRtree([LineString(r["points_xy"]) for r in roads])
    plots = STRtree([Polygon(b["footprint_xy"]) for b in records["buildings"]])
    trunks = STRtree([Point(v["x"], v["y"]) for v in records["vegetation"] if v["height_m"] >= 3])
    for building, source in zip(records["buildings"], observations, strict=True):
        _frontage(
            building, roads, streets, plots, trunks, rasters, profile["dark_rgbnir"],
            source["tags"].get("addr:street"),
        )
    # The right of way stays open across intersections and mapped access ways.
    paved = STRtree(
        [LineString(r["points_xy"]).buffer(0.5 * r["width_m"]) for r in records["roads"]]
    )
    aprons = STRtree([LineString(a) for r in roads for a in r.get("aprons", [])])
    indices = {r["instance_id"]: i for i, r in enumerate(records["roads"])}
    bounds = box(*rasters.project.grid.bounds)
    props = []
    parked = []
    highest = max(
        [0, *(item["instance_id"] for item in landuse), *utilities.poles, *(s["instance_id"] for s in utilities.spans)]
        + [item["instance_id"] for layer in records.values() for item in layer]
    )
    for road, line in zip(roads, streets.geometries, strict=True):
        key = road["instance_id"]
        i = indices[key]
        half = road["width_m"] / 2
        if road.get("curb") == "no" or road["material"] != "asphalt_weathered":
            continue
        _furnish(road, plots, aprons, trunks, paved)
        if "sidewalk" not in road:
            for sign in (-1, 1):
                _verge(road, sign, line, rasters, profile["dark_rgbnir"], bounds)
            road["sidewalk"] = "inferred"
        for sign in (-1, 1):
            # Stop the sidewalk and curb independently around junctions.
            offset = line.offset_curve(sign * (half + 1.4))
            for j in sorted(paved.query(offset, predicate="dwithin", distance=1.6)):
                if j == i:
                    continue
                shape = paved.geometries[j].intersection(offset.buffer(1.6))
                for ring in getattr(shape, "geoms", [shape]):
                    if ring.is_empty:
                        continue
                    bounds_xy = ring.bounds
                    road.setdefault("crossings", []).append([sign, *bounds_xy])
            if half < 3.35 or road.get("parking") in {"no", "no_parking", "no_stopping"}:
                continue
            # Independently seed each side. Work only on the in-bounds portion
            # of long OSM ways, retaining chainage from the original endpoint.
            clipped = line.intersection(bounds)
            for piece in getattr(clipped, "geoms", [clipped]):
                if piece.length < 11:
                    continue
                start = line.project(Point(piece.coords[0]))
                for slot in range(math.floor(start / 45), math.ceil((start + piece.length) / 45)):
                    seed = hashlib.blake2s(f"{key}/{sign}/{slot}".encode()).digest()
                    station = 45 * slot + 6 + 33 * seed[0] / 255
                    if not start + 5 < station < start + piece.length - 5:
                        continue
                    a, b = (np.array(line.interpolate(station + d).coords[0]) for d in (-3, 3))
                    if np.linalg.norm(b - a) < 5.96:
                        continue
                    axis = (b - a) / np.linalg.norm(b - a)
                    normal = np.array([-axis[1], axis[0]]) * sign
                    pos = (a + b) / 2 + normal * (half - 1.32)
                    point = Point(pos)
                    # Reject a tilted or broken verge. Sample both axle lines
                    # so a retaining bank cannot prop up one side of the car.
                    wheels = np.array([pos + x * axis + y * normal for x in (-1.4, 1.4) for y in (-1, 1)])
                    heights = np.array(list(rasters.files["dtm"].sample(wheels + rasters.project.origin)))[:, 0]
                    if not np.isfinite(heights).all() or np.max(np.abs(heights[::2] - heights[1::2])) > 0.21:
                        continue
                    if any(j != i for j in paved.query(point, predicate="dwithin", distance=5)):
                        continue
                    if len(aprons.query(point, predicate="dwithin", distance=5)) or len(
                        trunks.query(point, predicate="dwithin", distance=3)
                    ):
                        continue
                    if any(np.linalg.norm(pos - other) < 7 for other in parked):
                        continue
                    parked.append(pos)
                    props.append(
                        dict(
                            instance_id=highest + len(props) + 1,
                            plugin="suburban_vehicle",
                            x=float(pos[0]),
                            y=float(pos[1]),
                            yaw_deg=math.degrees(math.atan2(sign * axis[1], sign * axis[0])),
                            variant=seed[1] % 6,
                            source="inferred",
                        )
                    )
    return props
