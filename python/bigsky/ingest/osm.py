"""Overpass features in project-local metres, retaining OSM tags and source IDs."""

import itertools
import os
from collections import defaultdict

from shapely import LineString, Polygon, box, get_parts, make_valid
from shapely.ops import polygonize, unary_union

from ..project import save_json


def _geometry(project, element, linear):
    def points(way):
        return [project.project(p["lon"], p["lat"]) for p in way.get("geometry", []) if p]

    if element["type"] == "relation":
        rings = defaultdict(list)
        for member in element["members"]:
            coords = points(member)
            if len(coords) > 1:
                rings[member["role"] or "outer"].append(LineString(coords))
        outer = unary_union(list(polygonize(rings["outer"])))
        return outer.difference(unary_union(list(polygonize(rings["inner"]))))
    coords = points(element)
    if linear and len(coords) >= 2:
        return LineString(coords)
    if len(coords) >= 4 and coords[0] == coords[-1]:
        return make_valid(Polygon(coords))


DEFAULT_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
)


def _fetch(client, query):
    override = os.getenv("OVERPASS_URL")
    endpoints = (override,) if override else DEFAULT_ENDPOINTS
    last_error = None
    for endpoint in endpoints:
        try:
            response = client.post(endpoint, data={"data": query}, timeout=90)
            response.raise_for_status()
            data = response.json()
            if (
                data.get("error")
                or data.get("remark")
                or not isinstance(data.get("elements"), list)
            ):
                raise ValueError(
                    f"Overpass: {data.get('error') or data.get('remark') or 'No elements array'}"
                )
            return endpoint, data
        except Exception as err:
            last_error = err
            if override:
                raise
    raise last_error


def _overhead(project, elements, aoi):
    """Keep way topology, including anchors just beyond the survey boundary."""
    poles = {}
    spans = []
    for el in elements:
        tags = el.get("tags", {})
        if el["type"] == "node":
            lamp = tags.get("highway") == "street_lamp" and tags.get("support", "pole") == "pole"
            if tags.get("power") != "pole" and not lamp:
                continue
            poles[el["id"]] = {
                "osm_id": f"node/{el['id']}",
                "tags": tags,
                "xy": project.project(el["lon"], el["lat"]),
            }
        elif tags.get("power") == "minor_line" and tags.get("location", "overhead") == "overhead":
            points = el["geometry"]
            for i, (a, b) in enumerate(itertools.pairwise(points)):
                if not a or not b:
                    continue
                pair = [project.project(p["lon"], p["lat"]) for p in (a, b)]
                line = LineString(pair)
                if not line.intersects(aoi) or line.length < 0.1:
                    continue
                ids = el["nodes"][i : i + 2]
                for node, xy in zip(ids, pair, strict=True):
                    poles.setdefault(node, {"osm_id": f"node/{node}", "tags": {}, "xy": xy})
                spans.append(
                    {
                        "osm_id": f"way/{el['id']}",
                        "tags": tags,
                        "poles": [f"node/{n}" for n in ids],
                    }
                )
    return sorted(poles.values(), key=lambda p: p["osm_id"]), spans


def ingest(project, client):
    w, s, e, n = project.config["bbox_wgs84"]
    query = f"""[out:json][timeout:90][bbox:{s},{w},{n},{e}];
    (way[building]; way[highway]; way[waterway]; way[landuse]; way[natural];
     way[power=minor_line]; node[power=pole]; node[highway=street_lamp];
     way[amenity=parking]; way[leisure~"^(pitch|swimming_pool)$"];
     rel[amenity=parking][type=multipolygon]; rel[leisure~"^(pitch|swimming_pool)$"][type=multipolygon];
     rel[building][type=multipolygon]; rel[landuse][type=multipolygon]; rel[natural][type=multipolygon];);
    out body geom;"""
    endpoint, data = _fetch(client, query)
    result = {"buildings": [], "roads": [], "waterways": [], "landuse": []}
    aoi = box(*project.grid.bounds)
    members = set()
    elements = sorted(data["elements"], key=lambda el: (el["type"], el["id"]))
    for element in elements:
        tags = element["tags"]
        if element["type"] == "node" or tags.get("power") == "minor_line":
            continue
        if tags.get("building", "no") != "no":
            key = "buildings"
        elif "highway" in tags:
            key = "roads"
        elif "waterway" in tags:
            key = "waterways"
        else:
            key = "landuse"
        if (element["id"], key) in members:
            continue
        linear = key in ("roads", "waterways")
        geom = _geometry(project, element, linear)
        if geom is None or not geom.intersects(aoi):
            continue
        if element["type"] == "relation":
            members.update(
                (m["ref"], key)
                for m in element["members"]
                if m["type"] == "way" and m["role"] != "inner"
            )
        for part in get_parts(geom):
            record = {"osm_id": f"{element['type']}/{element['id']}", "tags": tags}
            if linear and isinstance(part, LineString) and part.length > 0:
                record["points_xy"] = list(part.coords)
            elif not linear and isinstance(part, Polygon) and part.area > 0:
                record["footprint_xy"] = list(part.exterior.coords)[:-1]
                record["holes_xy"] = [list(ring.coords)[:-1] for ring in part.interiors]
            else:
                continue
            result[key].append(record)
    instance = 1
    for records in result.values():
        for record in records:
            record["instance_id"] = instance
            instance += 1
    result["poles"], result["power_lines"] = _overhead(project, elements, aoi)
    save_json(project.ingested / "osm.json", result)
    return dict(
        endpoint=endpoint,
        **data["osm3s"],
        counts={k: len(v) for k, v in result.items()},
    )
