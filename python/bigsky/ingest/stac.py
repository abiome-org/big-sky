"""Read only AOI-intersecting COG blocks, mosaicking the best valid pixels first."""

import itertools
import json
import math
import warnings
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import partial

import numpy as np
import rasterio
import requests
from rasterio.coords import disjoint_bounds
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

API = "https://planetarycomputer.microsoft.com/api/"


def search(client, collection, bbox, **filters):
    url = API + "stac/v1/search"
    params = dict(collections=collection, bbox=",".join(map(str, bbox)), limit=100, **filters)
    while url:
        response = client.get(url, params=params, timeout=60)
        response.raise_for_status()
        page = response.json()
        yield from page["features"]
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
        params = None


def acquisition(feature):
    props = feature["properties"]
    return props.get("datetime") or props.get("start_datetime") or ""


def sources(client, collection, bbox):
    if collection == "sentinel-2-l2a":
        start = datetime.now(UTC).year - 2
        items = search(
            client,
            collection,
            bbox,
            datetime=f"{start}-01-01T00:00:00Z/..",
            query=json.dumps({"eo:cloud_cover": {"lt": 15}}),
        )
        # Prefer low cloud within a recent season. SCL rejects local shadows and snow.
        return sorted(
            items, key=lambda f: (f["properties"]["eo:cloud_cover"] // 3, -int(acquisition(f)[:4]))
        )
    items = sorted(search(client, collection, bbox), key=acquisition, reverse=True)
    if collection == "naip":
        return sorted(
            (f for f in items if len(f["assets"]["image"].get("eo:bands", [])) >= 4),
            key=lambda f: not (5 <= int(acquisition(f)[5:7]) <= 9),
        )
    if collection == "3dep-seamless":
        return sorted(items, key=lambda f: not f["id"].endswith("-13"))
    return items


# Sentinel-2 L2A reflectance bands per mosaic band count.
SENTINEL2_BANDS = {2: ["B04", "B08"], 4: ["B04", "B03", "B02", "B08"]}
# SCL vegetation, bare soil, water and unclassified. Rejects shadow, cloud and snow.
CLEAR_SCL = [4, 5, 6, 7]


def _readers(stack, feature, token, grid, keys):
    collection = feature["collection"]
    assets = feature["assets"]
    readers = []
    for key in keys:
        asset = assets[key]
        src = stack.enter_context(rasterio.open(asset["href"] + "?" + token))
        options = dict(
            grid,
            # Preserve native NAIP DN through reprojection, including pavement edges.
            resampling=Resampling.nearest if key in ("SCL", "image") else Resampling.bilinear,
            dtype="float32",
            nodata=np.nan,
        )
        if collection == "naip":
            options["src_nodata"] = 0
        view = stack.enter_context(WarpedVRT(src, **options))
        meta = asset.get("raster:bands", [{}])[0]
        if key.startswith("B"):
            # Some L2A items omit raster:bands. Baseline 04.00 introduced
            # the -1000 DN offset before division by QUANTIFICATION_VALUE.
            baseline = float(feature["properties"]["s2:processing_baseline"])
            meta = {"scale": 1e-4, "offset": -0.1 if baseline >= 4 else 0, **meta}
        readers.append((view, meta))
    return readers


def _read(readers, window, count):
    if len(readers) == 1:
        return readers[0][0].read(list(range(1, count + 1)), window=window)
    bands = []
    for view, meta in readers:
        samples = view.read(1, window=window)
        bands.append(samples * meta.get("scale", 1) + meta.get("offset", 0))
    pixels = np.stack(bands[:-1])
    pixels[:, ~np.isin(bands[-1], CLEAR_SCL)] = np.nan
    return pixels


def mosaic(project, client, name, items, gsd, count, required=True, *, bounds=None):
    w, s, e, n = bounds or project.utm_bounds(project.grid.bounds)
    if gsd >= 1.0:
        w, s = math.floor(w / gsd) * gsd, math.floor(s / gsd) * gsd
        e, n = math.ceil(e / gsd) * gsd, math.ceil(n / gsd) * gsd
        width, height = round((e - w) / gsd), round((n - s) / gsd)
    else:
        width, height = math.ceil((e - w) / gsd), math.ceil((n - s) / gsd)
    grid = {
        "crs": project.crs,
        "width": width,
        "height": height,
        "transform": from_bounds(w, s, e, n, width, height),
    }
    dest = project.ingested / (name + ".tif")
    tmp = dest.with_suffix(".partial.tif")
    tokens = {}
    used = []
    remaining = width * height
    with (
        rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            GDAL_HTTP_MAX_RETRY="2",
            GDAL_HTTP_RETRY_DELAY="1",
            GDAL_HTTP_TIMEOUT="60",
            GDAL_CACHEMAX=128 * 1024**2,
        ),
        rasterio.open(
            tmp,
            "w+",
            driver="GTiff",
            dtype="float32",
            nodata=np.nan,
            count=count,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="deflate",
            predictor=3,
            BIGTIFF="IF_SAFER",
            **grid,
        ) as dst,
    ):
        missing = dict(dst.block_windows())
        for feature in items:
            extent = transform_bounds("EPSG:4326", project.crs, *feature["bbox"])
            windows = [
                (key, win)
                for key, win in missing.items()
                if not disjoint_bounds(dst.window_bounds(win), extent)
            ]
            if not windows:
                continue
            collection = feature["collection"]
            if collection not in tokens:
                try:
                    response = client.get(API + "sas/v1/token/" + collection, timeout=30)
                    response.raise_for_status()
                    tokens[collection] = response.json()["token"]
                except requests.RequestException:
                    if not collection.startswith("3dep-lidar-"):
                        raise
                    warnings.warn(f"Could not sign {collection} assets", stacklevel=2)
                    tokens[collection] = None
            if not tokens[collection]:
                continue
            added = 0
            try:
                with ExitStack() as stack:
                    opened = partial(_readers, stack, feature, tokens[collection], grid)
                    if collection == "sentinel-2-l2a":
                        keys, scl = SENTINEL2_BANDS[count], opened(["SCL"])
                    else:
                        keys, scl = ["image" if collection == "naip" else "data"], []
                    readers = []
                    for key, win in windows:
                        old = dst.read(window=win)
                        vacant = ~np.isfinite(old[0])
                        # Pixels that are never clear keep every scene in play, and the
                        # classification is far smaller than the bands.
                        if scl and not np.isin(
                            scl[0][0].read(1, window=win)[vacant], CLEAR_SCL
                        ).any():
                            continue
                        if not readers:
                            readers = opened(keys) + scl
                            resolution = list(readers[0][0].src_dataset.res)
                            source_crs = readers[0][0].src_dataset.crs.to_string()
                        data = _read(readers, win, count)
                        take = vacant & np.isfinite(data).all(axis=0)
                        if take.any():
                            old[:, take] = data[:, take]
                            dst.write(old, window=win)
                            added += int(take.sum())
                        if np.all(~vacant | take):
                            del missing[key]
            except rasterio.errors.RasterioError:
                # GDAL exception strings can contain signed asset URLs.
                warnings.warn(f"Unable to read COG for {feature['id']}", stacklevel=2)
            if added:
                remaining -= added
                used.append(
                    {
                        "collection": collection,
                        "id": feature["id"],
                        "acquired": acquisition(feature),
                        "source_resolution": resolution,
                        "source_crs": source_crs,
                        "pixels": added,
                    }
                )
                if not remaining:
                    break
    if not used:
        tmp.unlink()
        if required:
            raise ValueError(f"No valid {name} data covering the project")
        dest.unlink(missing_ok=True)
        warnings.warn(f"No {name} coverage", stacklevel=2)
    else:
        tmp.replace(dest)
    return {"scenes": used, "grid_spacing_m": gsd, "coverage": 1 - remaining / (width * height)}


def seamless(client, bbox):
    yield from sources(client, "3dep-seamless", bbox)


def ingest(project, client, source):
    bbox = project.config["bbox_wgs84"]
    if source == "regional_dem":
        w, s, e, n = project.utm_bounds(project.grid.bounds)
        x, y = (w + e) / 2, (s + n) / 2
        half = max(10000, (e - w) / 2 + 1000, (n - s) / 2 + 1000)
        bounds = x - half, y - half, x + half, y + half
        bbox = transform_bounds(project.crs, "EPSG:4326", *bounds)
        items = sorted(seamless(client, bbox), key=lambda f: not f["id"].endswith("-1"))
        return mosaic(project, client, source, items, 30, 1, bounds=bounds)
    if source == "naip":
        items = sources(client, "naip", bbox)
        if not items:
            raise ValueError("No four-band NAIP scenes covering the project")
        # Follow the preferred acquisition, not older gap-filling scenes.
        props = items[0]["properties"]
        spacing = props.get("gsd") or abs(props["proj:transform"][0])
        return mosaic(project, client, "naip", items, min(1.0, max(0.25, spacing)), 4)
    if source == "sentinel2":
        items = sources(client, "sentinel-2-l2a", bbox)
        result = {
            name: mosaic(
                project,
                client,
                name,
                (f for f in items if int(acquisition(f)[5:7]) in months),
                10,
                2,
                required=False,
            )
            for name, months in (("summer", range(6, 9)), ("spring", range(2, 6)))
        }
        # Surface-reflectance RGB+NIR for orbital residuals. Leaf-on scenes in the
        # NAIP flight season come first; the stable sort keeps the cloud order.
        leaf_on = sorted(items, key=lambda f: not 5 <= int(acquisition(f)[5:7]) <= 9)
        rgbn = mosaic(project, client, "sentinel2_rgbn", leaf_on, 10, 4, required=False)
        rgbn["bands"] = SENTINEL2_BANDS[4]
        if rgbn["scenes"]:
            rgbn["path"] = "sentinel2_rgbn.tif"
        result["rgbn"] = rgbn
        return result

    results = {}
    for kind in ("dtm", "dsm", "hag"):
        try:
            items = sources(client, "3dep-lidar-" + kind, bbox)
        except requests.RequestException:
            warnings.warn(f"LiDAR {kind} catalog unavailable", stacklevel=2)
            items = []
        if kind == "dtm":
            items = itertools.chain(items, seamless(client, bbox))
        results[kind] = mosaic(project, client, kind, items, 1, 1, required=kind == "dtm")
    return results
