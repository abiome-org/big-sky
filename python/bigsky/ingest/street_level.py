"""Geolocated photos and horizontal line-of-sight matching in local metres."""

import hashlib
import math
import os
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
import shapely
from PIL import Image, ImageOps
from shapely import Point, Polygon, STRtree, box

from ..project import load_json, save_json


def _exif(image):
    gps = image.getexif().get_ifd(34853)

    def decimal(coords, ref):
        angle = sum(float(value) / 60**i for i, value in enumerate(coords))
        return -angle if ref in ("S", "W") else angle

    result = {}
    if all(k in gps for k in (1, 2, 3, 4)):
        result.update(lat=decimal(gps[2], gps[1]), lon=decimal(gps[4], gps[3]))
    if 17 in gps:
        result["bearing"] = float(gps[17])
    return result


def local_photos(directory):
    root = Path(directory).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    entries = {}
    for path in files:
        if path.suffix.lower() == ".geojson":
            for f in load_json(path)["features"]:
                lon, lat = f["geometry"]["coordinates"][:2]
                props = f["properties"]
                target = (path.parent / props["path"]).resolve()
                if not target.is_relative_to(path.parent if root.is_file() else root):
                    raise ValueError("GeoJSON photos must be inside the local photo folder")
                entries[target] = dict(props, lon=lon, lat=lat)
        elif path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}:
            entries.setdefault(path, {})
    for path, props in entries.items():
        with Image.open(path) as im:
            meta = _exif(im)
        for sidecar in (path.with_suffix(".json"), Path(str(path) + ".json")):
            if sidecar.exists():
                meta.update(load_json(sidecar))
        meta.update(props)
        if "lat" not in meta or "lon" not in meta:
            warnings.warn(f"Skipping photo without coordinates: {path.name}", stacklevel=2)
            continue
        yield {
            "source": "local",
            "path": str(path),
            "lat": meta["lat"],
            "lon": meta["lon"],
            "bearing": meta.get("bearing"),
            "fov": meta.get("fov", 65),
        }


def commons(client, bbox):
    w, s, e, n = bbox
    params = {
        "action": "query",
        "format": "json",
        "generator": "geosearch",
        "ggsnamespace": 6,
        "ggsbbox": f"{n}|{w}|{s}|{e}",
        "ggslimit": 100,
        "prop": "coordinates|imageinfo",
        "iiprop": "url|extmetadata|metadata|mime",
        "iiurlwidth": 960,
    }
    while True:
        response = client.get("https://commons.wikimedia.org/w/api.php", params=params, timeout=40)
        response.raise_for_status()
        body = response.json()
        if "error" in body:
            raise ValueError(body["error"]["info"])
        for page in body.get("query", {}).get("pages", {}).values():
            if not page.get("coordinates") or not page.get("imageinfo"):
                continue
            pos = page["coordinates"][0]
            info = page["imageinfo"][0]
            if (
                info.get("mime") not in ("image/jpeg", "image/png", "image/webp")
                or "thumburl" not in info
            ):
                continue
            meta = {m["name"]: m["value"] for m in info.get("metadata", [])}
            ext = info.get("extmetadata", {})
            bearing = meta.get("GPSImgDirection")
            if bearing is not None:
                from fractions import Fraction

                bearing = float(Fraction(str(bearing)))
            yield {
                "source": "commons",
                "title": page["title"],
                "lat": pos["lat"],
                "lon": pos["lon"],
                "url": info["thumburl"],
                "page": info["descriptionurl"],
                "bearing": bearing,
                "fov": 65,
                "attribution": {
                    k: ext[k]["value"]
                    for k in ("Artist", "Credit", "LicenseUrl", "LicenseShortName")
                    if k in ext
                },
            }
        if "continue" not in body:
            break
        params.update(body["continue"])


def mapillary(client, bbox):
    token = os.environ["MAPILLARY_ACCESS_TOKEN"]
    params = {
        "bbox": ",".join(map(str, bbox)),
        "limit": 500,
        "fields": "id,geometry,compass_angle,computed_compass_angle,thumb_1024_url,camera_type,captured_at",
    }
    url = "https://graph.mapillary.com/images"
    while url:
        response = client.get(
            url, params=params, headers={"Authorization": "OAuth " + token}, timeout=45
        )
        if not response.ok:
            raise ValueError(f"Mapillary API returned HTTP {response.status_code}")
        body = response.json()
        for item in body["data"]:
            if not item.get("thumb_1024_url"):
                continue
            lon, lat = item["geometry"]["coordinates"]
            yield {
                "source": "mapillary",
                "image_id": item["id"],
                "lat": lat,
                "lon": lon,
                "url": item["thumb_1024_url"],
                "captured_at": item.get("captured_at"),
                "bearing": item.get("computed_compass_angle", item.get("compass_angle")),
                "fov": 360 if item.get("camera_type") == "spherical" else 65,
            }
        url = body.get("paging", {}).get("next")
        params = None


def _photo_bounds(bbox):
    # Geosearch endpoints limit the extent of an individual query.
    w, s, e, n = bbox
    xs = np.linspace(w, e, math.ceil((e - w) / 0.07) + 1)
    ys = np.linspace(s, n, math.ceil((n - s) / 0.07) + 1)
    for x in range(len(xs) - 1):
        for y in range(len(ys) - 1):
            yield xs[x], ys[y], xs[x + 1], ys[y + 1]


def ingest(project, client, street_dir):
    sources = []
    if street_dir:
        sources.append(local_photos(street_dir))
    else:
        for bbox in _photo_bounds(project.config["bbox_wgs84"]):
            sources.append(commons(client, bbox))
            if os.getenv("MAPILLARY_ACCESS_TOKEN"):
                sources.append(mapillary(client, bbox))
    folder = project.ingested / "street"
    folder.mkdir(exist_ok=True)
    records = []
    seen = set()
    failures = 0
    for source in sources:
        try:
            for photo in source:
                url = photo.pop("url", None)
                identity = photo.get("image_id") or photo.get("page") or photo["path"]
                photo_id = hashlib.sha256(str(identity).encode()).hexdigest()[:20]
                if photo_id in seen:
                    continue
                seen.add(photo_id)
                dest = folder / (photo_id + ".jpg")
                x, y = project.project(float(photo["lon"]), float(photo["lat"]))
                bearing = photo["bearing"]
                fov = float(photo["fov"])
                if not (0 < fov <= 360 and (bearing is None or math.isfinite(float(bearing)))):
                    raise ValueError(f"Invalid camera orientation for {identity}")
                try:
                    if url:
                        r = client.get(url, timeout=30)
                        r.raise_for_status()
                        content = BytesIO(r.content)
                    else:
                        content = photo["path"]
                    with Image.open(content) as im:
                        thumb = ImageOps.exif_transpose(im).convert("RGB")
                        thumb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                        thumb.save(dest, quality=91)
                except (requests.RequestException, OSError):
                    failures += 1
                    warnings.warn(f"Could not read street photo {identity}", stacklevel=2)
                    continue
                if bearing is not None:
                    # True north and UTM grid north diverge away from the central meridian.
                    nx, ny = project.project(float(photo["lon"]), float(photo["lat"]) + 1e-5)
                    photo["grid_bearing"] = (
                        float(bearing) + math.degrees(math.atan2(nx - x, ny - y))
                    ) % 360
                photo.update(
                    id=photo_id,
                    x=x,
                    y=y,
                    fov=fov,
                    bearing=None if bearing is None else float(bearing) % 360,
                    thumbnail=str(dest.relative_to(project.root)),
                )
                records.append(photo)
        except (requests.RequestException, ValueError) as exc:
            if street_dir:
                raise
            warnings.warn(f"Street service unavailable ({type(exc).__name__})", stacklevel=2)
            failures += 1
    if failures and not records:
        raise ValueError("No street photos could be downloaded. Retry or use --street-dir.")
    save_json(project.ingested / "street.json", records)
    return {
        "photos": len(records),
        "failures": failures,
        "sources": sorted({p["source"] for p in records}),
    }


class VisibilityIndex:
    """Cast rays through angular intervals bounded by polygon vertices.

    A wall stops a ray. Crowns may be visible in front of it without blocking
    the entire facade. Unknown headings yield candidates only.
    """

    def __init__(self, buildings, trees=()):
        self.nwalls = len(buildings)
        self.ids = [f["instance_id"] for f in (*buildings, *trees)]
        self.geometry = [Polygon(b["footprint_xy"], b.get("holes_xy")) for b in buildings]
        self.geometry.extend(
            Point(t["x"], t["y"]).buffer(t["crown_radius_m"], quad_segs=3) for t in trees
        )
        self.index = STRtree(self.geometry)

    def match(self, photo, max_distance=85):
        x, y = photo["x"], photo["y"]
        camera = Point(x, y)
        d = max_distance
        nearby = self.index.query(box(x - d, y - d, x + d, y + d))
        candidates = {int(i): self.geometry[i].distance(camera) for i in nearby}
        candidates = {i: r for i, r in candidates.items() if 0 < r <= d}
        bearing = photo.get("bearing")
        half = photo.get("fov", 65) / 2 if bearing is not None else 180
        heading = photo.get("grid_bearing", bearing) or 0
        edges = {-half, half}
        for i in candidates:
            coords = np.asarray(self.geometry[i].exterior.coords)
            angles = (
                np.degrees(np.arctan2(coords[:, 0] - x, coords[:, 1] - y)) - heading + 180
            ) % 360 - 180
            edges.update(angles[np.abs(angles) < half])
        # Intersect the full ray fan in GEOS, then reduce to the first
        # opaque hit on each ray before ranking the visible instances.
        edges = np.array(sorted(edges))
        angles = np.radians(heading + 0.5 * (edges[1:] + edges[:-1]))
        endpoints = np.column_stack((np.sin(angles), np.cos(angles))) * d + (x, y)
        rays = shapely.linestrings(
            np.stack([np.broadcast_to((x, y), endpoints.shape), endpoints], axis=1)
        )
        ray_idx, objects = self.index.query(rays, predicate="intersects")
        keep = np.isin(objects, list(candidates))
        ray_idx, objects = ray_idx[keep], objects[keep]
        hits = shapely.intersection(rays[ray_idx], self.index.geometries[objects])
        distances = shapely.distance(hits, camera)
        walls = objects < self.nwalls
        limit = np.full(len(rays), float(d))
        np.minimum.at(limit, ray_idx[walls], distances[walls])
        visible = {}
        for i, r in zip(
            objects[distances <= limit[ray_idx]], distances[distances <= limit[ray_idx]], strict=True
        ):
            visible[i] = min(visible.get(i, d), float(r))
        return [
            {
                "instance_id": self.ids[i],
                "kind": "building" if i < self.nwalls else "vegetation",
                "distance_m": round(visible[i], 2),
                "direction_known": bearing is not None or photo.get("fov") == 360,
            }
            for i in sorted(visible, key=lambda k: (visible[k], self.ids[k]))
        ]


def match_photos(project, buildings, trees):
    path = project.ingested / "street.json"
    photos = load_json(path) if path.exists() else []
    if photos:
        index = VisibilityIndex(buildings, trees)
        for photo in photos:
            photo["matches"] = index.match(photo)
    save_json(project.observations / "street_index.json", photos)
    return photos
