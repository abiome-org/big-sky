"""SoilGrids 2.0 depth profiles at native 250 m support on a project workspace.

SoilGrids is a set of static soil property predictions on an Interrupted Goode Homolosine
250 m grid, not a measurement of current soil water or live fuel moisture. This module
ingests ordinary upstream per-layer GeoTIFFs (or their published VRTs) into a compact
native-grid stack and queries it at a WGS84 location using the project's coordinates.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS as RasterioCRS
from rasterio.transform import from_origin
from rasterio.windows import Window

CREDIT = "ISRIC - World Soil Information, SoilGrids 2.0"
LICENSE = "CC BY 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
PAPERS = {
    "SoilGrids 2.0": "https://doi.org/10.5194/soil-7-217-2021",
    "water retention": "https://doi.org/10.1016/j.iswcr.2022.08.001",
}
CATALOGUES = {
    "wv0033": "https://data.isric.org/srv/api/records/14e7c761-6f87-4f4c-9035-adb282439a44",
    "wv1500": "https://data.isric.org/srv/api/records/f5a1188a-09f8-4ef6-b841-93f08e3903f4",
}
NOTE = (
    "Static SoilGrids predictions at native 250 m support. Not current soil water, "
    "field capacity or live fuel moisture. Quantiles are marginal prediction intervals, "
    "not joint samples."
)
PROJ4 = "+proj=igh +datum=WGS84 +units=m +no_defs"
CRS = RasterioCRS.from_proj4(PROJ4)
RESOLUTION_M = 250.0
GRID_ORIGIN = (-19949750.0, 8361000.0)
NODATA = -32768
DEPTHS = ("0-5", "5-15", "15-30", "30-60", "60-100", "100-200")
STATS = ("mean", "Q0.05", "Q0.5", "Q0.95")
PROPERTIES = {
    "clay": {"units": "g/kg fine earth", "raw_units": "g/kg fine earth", "divisor": 1.0},
    "wv0033": {"units": "m3/m3", "raw_units": "10-3cm3cm-3", "divisor": 1000.0, "suction_kpa": 33},
    "wv1500": {"units": "m3/m3", "raw_units": "10-3cm3cm-3", "divisor": 1000.0, "suction_kpa": 1500},
}
WATER_BASE = "https://storage.googleapis.com/isric-share-soilgrids/pre-release"
CLAY_BASE = "https://files.isric.org/soilgrids/latest/data"
STAT_ORDER = {stat: i for i, stat in enumerate(STATS)}


def _source_url(name: str, prop: str) -> str:
    if prop == "clay":
        return f"{CLAY_BASE}/clay/{name}.vrt"
    return f"{WATER_BASE}/{prop}/{name}.tif"


def _layers():
    layers = []
    for prop in ("clay", "wv0033", "wv1500"):
        for depth in DEPTHS:
            for stat in STATS:
                if prop == "clay" and (depth != "0-5" or stat != "mean"):
                    continue
                if prop != "clay" and depth != "0-5" and stat != "mean":
                    continue
                name = f"{prop}_{depth}cm_{stat}"
                layers.append(
                    {
                        "name": name,
                        "property": prop,
                        "depth": depth,
                        "depth_cm": [int(v) for v in depth.split("-")],
                        "stat": stat,
                        "units": PROPERTIES[prop]["units"],
                        "raw_units": PROPERTIES[prop]["raw_units"],
                        "source": _source_url(name, prop),
                    }
                )
    return tuple(layers)


LAYERS = _layers()
LAYER_BY_NAME = {layer["name"]: layer for layer in LAYERS}


def _path(project) -> Path:
    return project.root / "soil" / "soilgrids.tif"


def _bounds_window(bbox):
    """Native 250 m SoilGrids window covering a WGS84 bounding box."""
    w, s, e, n = bbox
    steps = 64
    lons, lats = [], []
    for i in range(steps + 1):
        t = i / steps
        lons.extend((w + (e - w) * t, w + (e - w) * t, w, e))
        lats.extend((s, n, s + (n - s) * t, s + (n - s) * t))
    x, y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(lons, lats)
    x0, y0 = GRID_ORIGIN
    col0 = math.floor((min(x) - x0) / RESOLUTION_M)
    col1 = math.ceil((max(x) - x0) / RESOLUTION_M)
    row0 = math.floor((y0 - max(y)) / RESOLUTION_M)
    row1 = math.ceil((y0 - min(y)) / RESOLUTION_M)
    width, height = col1 - col0, row1 - row0
    if width <= 0 or height <= 0:
        raise ValueError("Project bounds do not cover a SoilGrids cell")
    transform = from_origin(
        x0 + col0 * RESOLUTION_M, y0 - row0 * RESOLUTION_M, RESOLUTION_M, RESOLUTION_M
    )
    return col0, row0, width, height, transform


def _validate(ds, layer):
    crs = ds.crs.to_dict() if ds.crs else {}
    if crs.get("proj") != "igh" or str(crs.get("datum", "")).upper() != "WGS84":
        raise ValueError(
            f"{layer['name']}: expected Interrupted Goode Homolosine (WGS84), got {ds.crs}"
        )
    if abs(ds.res[0] - RESOLUTION_M) > 1e-6 or abs(ds.res[1] - RESOLUTION_M) > 1e-6:
        raise ValueError(f"{layer['name']}: expected native 250 m support, got {ds.res}")
    transform = ds.transform
    if (
        transform.b != 0
        or transform.d != 0
        or abs(transform.a - RESOLUTION_M) > 1e-6
        or abs(transform.e + RESOLUTION_M) > 1e-6
    ):
        raise ValueError(f"{layer['name']}: expected a north-up 250 m grid, got {transform}")
    x0, y0 = GRID_ORIGIN
    col = (transform.c - x0) / RESOLUTION_M
    row = (y0 - transform.f) / RESOLUTION_M
    if abs(col - round(col)) > 1e-6 or abs(row - round(row)) > 1e-6:
        raise ValueError(f"{layer['name']}: not aligned to the native 250 m SoilGrids grid")
    if ds.count != 1 or ds.dtypes != ("int16",):
        raise ValueError(f"{layer['name']}: expected one int16 band, got {ds.dtypes}")
    if ds.nodata != NODATA:
        raise ValueError(f"{layer['name']}: expected nodata {NODATA}, got {ds.nodata}")
    if ds.scales != (1.0,) or ds.offsets != (0.0,):
        raise ValueError(
            f"{layer['name']}: expected unscaled packed values, got scales {ds.scales}, "
            f"offsets {ds.offsets}"
        )
    tags = ds.tags()
    mapped = tags.get("Mapped_units")
    if layer["property"] == "clay":
        if mapped not in (None, "g/kg", "g/kg fine earth"):
            raise ValueError(f"{layer['name']}: unexpected units {mapped!r}")
    elif mapped != layer["raw_units"]:
        raise ValueError(
            f"{layer['name']}: expected units {layer['raw_units']!r}, got {mapped!r}"
        )
    return int(round(col)), int(round(row)), tags


def _read_layer(layer, path, grid):
    col0, row0, width, height, _ = grid
    with rasterio.open(path) as ds:
        src_col0, src_row0, tags = _validate(ds, layer)
        gc0, gc1 = max(col0, src_col0), min(col0 + width, src_col0 + ds.width)
        gr0, gr1 = max(row0, src_row0), min(row0 + height, src_row0 + ds.height)
        if gc1 <= gc0 or gr1 <= gr0:
            raise ValueError(f"{layer['name']} does not cover the project bounds")
        block = ds.read(
            1, window=Window(gc0 - src_col0, gr0 - src_row0, gc1 - gc0, gr1 - gr0)
        )
    raw = np.full((height, width), NODATA, dtype=np.int16)
    raw[gr0 - row0 : gr1 - row0, gc0 - col0 : gc1 - col0] = block
    valid = raw != NODATA
    if valid.any() and (raw[valid].min() < 0 or raw[valid].max() > 1000):
        raise ValueError(f"{layer['name']}: packed values outside 0..1000")
    coverage = float(valid.mean())
    valid_values = raw[valid]
    return (
        raw,
        coverage,
        tags,
        int(valid_values.min()) if valid.any() else None,
        int(valid_values.max()) if valid.any() else None,
    )


def ingest(project, folder=None):
    """Load ordinary upstream SoilGrids layers into the project's native 250 m stack."""
    grid = _bounds_window(project.config["bbox_wgs84"])
    col0, row0, width, height, transform = grid
    local = Path(folder).expanduser().resolve() if folder else None
    if local is not None:
        if not local.is_dir():
            raise FileNotFoundError(local)
        sources = []
        for layer in LAYERS:
            for suffix in (".tif", ".vrt"):
                path = local / f"{layer['name']}{suffix}"
                if path.is_file():
                    sources.append((layer, path))
                    break
        if not sources:
            raise ValueError(
                f"No supported SoilGrids layers in {local}; expected upstream files such as "
                f"{LAYERS[0]['name']}.tif"
            )
    else:
        sources = [(layer, "/vsicurl/" + layer["source"]) for layer in LAYERS]

    arrays, metadata = [], []
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.vrt",
        VSI_CACHE="TRUE",
        GDAL_HTTP_TIMEOUT="60",
        GDAL_HTTP_MAX_RETRY="2",
        GDAL_HTTP_RETRY_DELAY="1",
    )
    with env:
        for layer, path in sources:
            try:
                raw, coverage, tags, low, high = _read_layer(layer, path, grid)
            except (OSError, rasterio.errors.RasterioError) as error:
                raise ValueError(
                    f"Unable to read SoilGrids layer {layer['name']} from {path}: {error}"
                ) from error
            arrays.append(raw)
            metadata.append(
                {
                    "name": layer["name"],
                    "property": layer["property"],
                    "depth_cm": layer["depth_cm"],
                    "stat": layer["stat"],
                    "units": layer["units"],
                    "raw_units": layer["raw_units"],
                    "source": layer["source"],
                    "outputs_version": tags.get("Outputs_version"),
                    "coverage": round(coverage, 6),
                    "valid_min": low,
                    "valid_max": high,
                    **({"local": str(path)} if local is not None else {}),
                }
            )

    dest = _path(project)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial.tif")
    accessed = datetime.now(UTC).date().isoformat()
    try:
        with rasterio.open(
            tmp,
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=len(arrays),
            dtype="int16",
            nodata=NODATA,
            transform=transform,
            crs=CRS,
            compress="deflate",
        ) as out:
            out.update_tags(
                credit=CREDIT,
                license=LICENSE,
                license_url=LICENSE_URL,
                accessed_utc=accessed,
                note=NOTE,
                crs_proj4=PROJ4,
                resolution_m=str(RESOLUTION_M),
                papers="; ".join(f"{k}: {v}" for k, v in PAPERS.items()),
                catalogues="; ".join(f"{k}: {v}" for k, v in CATALOGUES.items()),
            )
            for i, (meta, raw) in enumerate(zip(metadata, arrays, strict=True), 1):
                out.write(raw, i)
                out.set_band_description(i, meta["name"])
                out.update_tags(
                    i,
                    property=meta["property"],
                    depth_cm=f"{meta['depth_cm'][0]}-{meta['depth_cm'][1]}",
                    stat=meta["stat"],
                    mapped_units=meta["raw_units"],
                    outputs_version=meta["outputs_version"] or "",
                    source=meta["source"],
                )
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)

    left, bottom = transform.c, transform.f + transform.e * height
    right, top = transform.c + transform.a * width, transform.f
    return {
        "dataset": CREDIT,
        "credit": CREDIT,
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "papers": PAPERS,
        "catalogues": CATALOGUES,
        "accessed_utc": accessed,
        "crs": "Interrupted Goode Homolosine (WGS84)",
        "crs_proj4": PROJ4,
        "resolution_m": RESOLUTION_M,
        "grid": {
            "col": col0,
            "row": row0,
            "width": width,
            "height": height,
            "transform": [
                transform.a,
                transform.b,
                transform.c,
                transform.d,
                transform.e,
                transform.f,
            ],
            "bounds_igh": [left, bottom, right, top],
        },
        "path": "soil/soilgrids.tif",
        "layers": metadata,
        "note": NOTE,
    }


def profile(project, lon, lat):
    """Return the ingested SoilGrids profile at a WGS84 location."""
    if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Expected WGS84 longitude and latitude in degrees")
    path = _path(project)
    if not path.is_file():
        raise ValueError(
            f"No ingested SoilGrids data at {path}. "
            "Run sierra ingest DIR --sources soilgrids (or --soil-dir DIR)."
        )
    with rasterio.open(path) as ds:
        x, y = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lon, lat)
        row, col = ds.index(x, y)
        if not (0 <= row < ds.height and 0 <= col < ds.width):
            raise ValueError(f"({lon}, {lat}) lies outside the ingested SoilGrids extent")
        cx, cy = ds.xy(row, col)
        centre_lon, centre_lat = Transformer.from_crs(
            ds.crs, "EPSG:4326", always_xy=True
        ).transform(cx, cy)
        raw = ds.read(window=Window(col, row, 1, 1))[:, 0, 0]
        nodata = ds.nodata if ds.nodata is not None else NODATA
        values = {}
        for i, name in enumerate(ds.descriptions, 1):
            if not name:
                raise ValueError(f"{path}: band {i} has no SoilGrids layer name")
            tags = ds.tags(i)
            prop = tags.get("property") or name.split("_")[0]
            depth = tags.get("depth_cm") or name.split("_")[1].removesuffix("cm")
            stat = tags.get("stat") or name.split("_")[2]
            meta = PROPERTIES.get(prop)
            if meta is None:
                raise ValueError(f"{path}: unsupported SoilGrids property {prop!r}")
            raw_value = int(raw[i - 1])
            valid = raw_value != nodata
            entry = {
                "property": prop,
                "value": raw_value / meta["divisor"] if valid else None,
                "raw": raw_value if valid else None,
                "units": meta["units"],
                "raw_units": meta["raw_units"],
                "depth_cm": [int(v) for v in depth.split("-")],
                "stat": stat,
                "source": tags.get("source")
                or LAYER_BY_NAME.get(name, {}).get("source"),
                "outputs_version": tags.get("outputs_version") or None,
            }
            if "suction_kpa" in meta:
                entry["suction_kpa"] = meta["suction_kpa"]
            values[name] = entry
        tags = ds.tags()
        dataset = {
            "credit": tags.get("credit", CREDIT),
            "license": tags.get("license", LICENSE),
            "license_url": tags.get("license_url", LICENSE_URL),
            "papers": PAPERS,
            "catalogues": CATALOGUES,
            "accessed_utc": tags.get("accessed_utc"),
            "note": tags.get("note", NOTE),
            "crs": "Interrupted Goode Homolosine (WGS84)",
            "crs_proj4": tags.get("crs_proj4", PROJ4),
            "resolution_m": float(abs(ds.transform.a)),
        }
        return {
            "location": {
                "lon": float(lon),
                "lat": float(lat),
                "project_xy": list(map(float, project.project(lon, lat))),
                "project_crs": project.crs,
            },
            "cell": {
                "row": int(row),
                "col": int(col),
                "centre_lon": float(centre_lon),
                "centre_lat": float(centre_lat),
                "support_m": float(abs(ds.transform.a)),
                "crs": "Interrupted Goode Homolosine (WGS84)",
                "crs_proj4": dataset["crs_proj4"],
            },
            "dataset": dataset,
            "no_data": all(entry["value"] is None for entry in values.values()),
            "values": values,
        }
