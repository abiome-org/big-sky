"""Build one overhead network before partitioning spans into tiles."""

import math

import numpy as np
from shapely import LineString, Point, STRtree

from . import number, vegetation_start


def reviewed_network(lines):
    """Convert surveyed polylines to the same support topology as mapped ways."""
    nodes, spans = {}, []
    fields = {"points_xy", "height_m", "cables", "material", "sag_m", "cable_radius_m"}
    if not isinstance(lines, list):
        raise TypeError("Expected a list of surveyed power lines")
    for line in lines:
        if not isinstance(line, dict) or not line.keys() <= fields:
            raise ValueError(f"Expected power line fields from {sorted(fields)}")
        points = line.get("points_xy")
        count = line.get("cables", 3)
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError("A power line needs at least two support positions")
        if type(count) is not int or not 1 <= count <= 6:
            raise ValueError("Expected one to six cables")
        tags = {"power": "pole", "material": line.get("material", "wood")}
        if tags["material"] not in ("wood", "metal", "steel", "concrete"):
            raise ValueError("Unknown pole material")
        for key in ("height_m", "sag_m", "cable_radius_m"):
            if key in line:
                value = line[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {key}")
                if (key == "height_m" and value < 3) or (key == "cable_radius_m" and not value):
                    raise ValueError(f"Invalid {key}")
        if "height_m" in line:
            tags["height"] = line["height_m"]
        previous = None
        for p in points:
            if (
                not isinstance(p, list)
                or len(p) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in p)
            ):
                raise ValueError("Expected power line support coordinates [x, y] in metres")
            node = nodes.setdefault(
                tuple(p), {"osm_id": f"survey/{len(nodes)}", "xy": p, "tags": tags}
            )
            if node["tags"] != tags:
                raise ValueError("Conflicting properties on a shared pole")
            if previous is not None:
                if math.dist(previous["xy"], p) < 0.1:
                    raise ValueError("Coincident power line supports")
                span = {"poles": [previous["osm_id"], node["osm_id"]], "tags": {"cables": count}}
                for key in ("sag_m", "cable_radius_m"):
                    if key in line:
                        span[key] = line[key]
                spans.append(span)
            previous = node
    return list(nodes.values()), spans


class Utilities:
    def __init__(self, rasters, osm, trees, surveyed):
        self.poles, self.spans = {}, []
        added, extra_spans = reviewed_network(surveyed)
        mapped = osm.get("poles", [])
        routes = osm.get("power_lines", [])
        nodes = mapped + added
        if not nodes:
            return
        # Both tiles that see a span need identical endpoints. Sample the
        # project DEM once, clamping outlying anchors to its nearest edge.
        dtm = rasters.files["dtm"]
        xy = np.array([p["xy"] for p in nodes])
        left, bottom, right, top = dtm.bounds
        utm = np.clip(
            xy + rasters.project.origin,
            np.array([left, bottom]) + np.array(dtm.res) / 2,
            np.array([right, top]) - np.array(dtm.res) / 2,
        )
        ground = np.array(list(dtm.sample(utm)))[:, 0]
        start = vegetation_start(osm) + len(trees)
        # Reserve IDs for mapped spans before assigning any surveyed nodes.
        # Reviewing a missing route must leave existing instance labels intact.
        self.node_ids = [
            start + i + (len(routes) if i >= len(mapped) else 0) for i in range(len(nodes))
        ]
        index = {p["osm_id"]: i for i, p in enumerate(nodes)}
        directions = [[] for _ in nodes]
        cables = [0] * len(nodes)
        lines = []
        for j, span in enumerate(routes + extra_spans):
            a, b = (index[key] for key in span["poles"])
            u, v = xy[a], xy[b]
            d = v - u
            if np.linalg.norm(d) < 0.1:
                continue
            count = number(span["tags"].get("cables"), 3)
            if not 1 <= count <= 6 or count != int(count):
                continue
            count = int(count)
            for i in (a, b):
                directions[i].append(math.atan2(d[1], d[0]))
                cables[i] = max(cables[i], count)
            lines.append(LineString((u, v)))
            self.spans.append(
                dict(
                    instance_id=start + len(mapped) + j + (len(added) if j >= len(routes) else 0),
                    poles=[self.node_ids[a], self.node_ids[b]],
                    cables=count,
                    **{k: span[k] for k in ("sag_m", "cable_radius_m") if k in span},
                )
            )
        roads = STRtree([LineString(r["points_xy"]) for r in osm["roads"]])
        for i, p in enumerate(nodes):
            tags = p["tags"]
            key = self.node_ids[i]
            lamp = tags.get("highway") == "street_lamp"
            power = bool(cables[i]) or tags.get("power") == "pole"
            material = {
                "metal": "galvanized_steel",
                "steel": "galvanized_steel",
                "concrete": "cast_concrete",
                "wood": "weathered_timber",
            }.get(
                tags.get("material"),
                "weathered_timber" if power else "galvanized_steel",
            )
            # The arm is perpendicular to the span axis. Average doubled
            # angles so reversing a way does not flip a conductor crossing.
            angles = np.array(directions[i])
            arm = np.angle(np.exp(2j * angles).sum()) / 2 + math.pi / 2
            if lamp and len(roads):
                point = Point(xy[i])
                road = roads.geometries[roads.nearest(point)]
                delta = np.array(road.interpolate(road.project(point)).coords[0]) - xy[i]
                toward = math.atan2(delta[1], delta[0])
                if not cables[i]:
                    arm = toward
                elif math.cos(arm - toward) < 0:
                    arm += math.pi
            height = number(tags.get("height"), None)
            if not height or height < (3 if power else 1):
                height = 10.5 if power else 8
            pole = {
                "instance_id": key,
                "x": p["xy"][0],
                "y": p["xy"][1],
                "material": material,
                "height_m": height,
                "arm_azimuth_deg": math.degrees(arm),
                "cables": cables[i],
                "street_lamp": lamp,
            }
            if np.isfinite(ground[i]):
                pole["ground_z"] = float(ground[i])
            self.poles[key] = pole
        self.points = STRtree([Point(p) for p in xy])
        self.lines = STRtree(lines)

    def intersect(self, region):
        if not self.poles:
            return {}
        poles = {self.node_ids[i] for i in self.points.query(region, predicate="intersects")}
        spans = [self.spans[i] for i in sorted(self.lines.query(region, predicate="intersects"))]
        for span in spans:
            poles.update(span["poles"])
        return {"poles": [self.poles[k] for k in sorted(poles)], "power_lines": spans}
