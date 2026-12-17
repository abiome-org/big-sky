"""Observed fire perimeters and north-up Sentinel-2, MTBS and NAIP products."""

import math
import warnings
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine, array_bounds, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom

from ...ingest import session, stac
from ...project import save_json
from .residuals import display_reflectance

_NIFC = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
_WFIGS = _NIFC + "WFIGS_Interagency_Perimeters/FeatureServer/0/query"
_HISTORY = _NIFC + "InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0/query"

# Approximate ignition lon/lat and representative wind FROM (not time series).
# Colorado discovery timestamps are WFIGS record times, which can lag first reports.
# Camp start time is from https://www.fire.ca.gov/incidents/2018/11/8/camp-fire
KNOWN_FIRES = {
    "calwood_2020": {
        "incident_name": "Calwood",
        "ignition_lonlat": (-105.388, 40.153),
        "discovery_utc": "2020-10-17T18:17:00Z",
        "wind_speed_mps": 20,
        "wind_dir_from_deg": 292.5,
        "description": "Boulder foothills, CO. Dry ponderosa and grass, WNW 18–22 m/s.",
        "pre_window": ("2020-09-15", "2020-10-16"),
        "post_window": ("2020-11-01", "2020-12-10"),
    },
    "marshall_2021": {
        "incident_name": "Marshall",
        "ignition_lonlat": (-105.231, 39.956),
        "discovery_utc": "2021-12-30T22:38:00Z",
        "wind_speed_mps": 40,
        "wind_dir_from_deg": 292.5,
        "description": "Superior/Louisville, CO. Winter grass and WUI, WNW chinook gusts 36–45 m/s.",
        "pre_window": ("2021-11-15", "2021-12-29"),
        "post_window": ("2022-01-01", "2022-03-31"),
    },
    "camp_2018": {
        "incident_name": "Camp",
        "ignition_lonlat": (-121.437, 39.813),
        "discovery_utc": "2018-11-08T14:33:00Z",
        "wind_speed_mps": 22,
        "wind_dir_from_deg": 45,
        "description": "Paradise, CA. NE Jarbo Gap katabatic winds around 22 m/s.",
        "pre_window": ("2018-10-01", "2018-11-07"),
        "post_window": ("2018-11-26", "2018-12-31"),
    },
}


def fetch_nifc_perimeter(incident_name, bbox=None, min_acres=100.0, *, year=None):
    """Largest matching WGS84 Feature. Use the NIFC historical layer for legacy fires."""
    name = incident_name.strip().upper().replace("'", "''")
    if not name or not math.isfinite(min_acres) or min_acres < 0:
        raise ValueError("Expected an incident name and nonnegative minimum area")
    historical = year is not None and year < 2020
    if historical:
        url = _HISTORY
        title, area = "INCIDENT", "GIS_ACRES"
        fields = "FIRE_YEAR_INT,SOURCE,UNQE_FIRE_ID"
        restriction = f" AND FIRE_YEAR_INT = {int(year)}"
    else:
        url = _WFIGS
        title, area = "poly_IncidentName", "poly_GISAcres"
        fields = "attr_FireDiscoveryDateTime,attr_InitialLongitude,attr_InitialLatitude,attr_UniqueFireIdentifier"
        restriction = ""
        if year:
            restriction = f" AND attr_UniqueFireIdentifier LIKE '{int(year)}-%'"
    params = {
        "f": "geojson",
        "outSR": 4326,
        "returnGeometry": "true",
        "outFields": f"{title},{area},{fields}",
        "where": f"UPPER({title}) = '{name}' AND {area} >= {float(min_acres)}{restriction}",
        "orderByFields": f"{area} DESC",
        "resultRecordCount": 1,
    }
    if bbox is not None:
        params.update(
            geometry=",".join(map(str, bbox)),
            geometryType="esriGeometryEnvelope",
            inSR=4326,
            spatialRel="esriSpatialRelIntersects",
        )
    with session() as client:
        response = client.get(url, params=params, timeout=60)
        response.raise_for_status()
        result = response.json()
    if "error" in result:
        raise ValueError(f"NIFC query failed: {result['error']}")
    if not result["features"]:
        raise ValueError(f"No NIFC perimeter for {incident_name} in the search area")
    feature = result["features"][0]
    if (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
        raise ValueError("NIFC did not return a polygon")
    props = feature["properties"]
    stamp = props.get("attr_FireDiscoveryDateTime")
    discovery = (
        datetime.fromtimestamp(stamp / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if stamp else None
    )
    props.update(source=url, incident_name=props[title], acres=props[area], discovery_utc=discovery)
    return feature


def _interval(window):
    start, end = (date.fromisoformat(d) for d in window)
    if start > end:
        raise ValueError("Acquisition windows must be ordered")
    return f"{start}T00:00:00Z/{end}T23:59:59Z"


def _grid(shape, transform, crs):
    height, width = shape
    bbox = transform_bounds(crs, "EPSG:4326", *array_bounds(height, width, transform))
    return {"height": height, "width": width, "transform": transform, "crs": crs}, bbox


def _token(client, collection):
    response = client.get(stac.API + "sas/v1/token/" + collection, timeout=30)
    response.raise_for_status()
    return response.json()["token"]


def _band(item, key, token, grid):
    asset = item["assets"][key]
    categorical = key in ("SCL", "burn-severity")
    with (
        rasterio.open(asset["href"] + "?" + token) as src,
        WarpedVRT(
            src,
            **grid,
            resampling=Resampling.nearest if categorical else Resampling.bilinear,
            dtype="float32",
            src_nodata=0,
            nodata=np.nan,
        ) as view,
    ):
        samples = view.read(1)
    if categorical:
        return samples
    meta = asset.get("raster:bands", [{}])[0]
    baseline = float(item["properties"]["s2:processing_baseline"])
    return samples * meta.get("scale", 1e-4) + meta.get("offset", -0.1 if baseline >= 4 else 0)


def _ratio(a, b):
    return np.divide(a - b, a + b, out=np.full_like(a, np.nan), where=(a + b) > 0)


def _native_grid(grid):
    """The same bounds at Sentinel-2's native 10 m visible and near-infrared spacing."""
    factor = max(1, round(abs(grid["transform"].a) / 10))
    if factor == 1:
        return grid
    return dict(
        grid,
        height=grid["height"] * factor,
        width=grid["width"] * factor,
        transform=grid["transform"] @ Affine.scale(1 / factor),
    )


def _sentinel(client, token, bbox, grid, window, *, pre, rgbn_grid=None):
    """Fill holes in cloud order, always taking all bands of a pixel from one scene.

    NBR (and pre-fire NDVI) fill ``grid``. RGB+NIR reflectance fills ``rgbn_grid``
    independently with its own scene mask, so both stay cloud-free at their spacing.
    """
    rgbn_grid = rgbn_grid or grid
    items = sorted(
        stac.search(client, "sentinel-2-l2a", bbox, datetime=_interval(window)),
        key=lambda f: f["properties"]["eo:cloud_cover"],
    )
    nbr = np.full((grid["height"], grid["width"]), np.nan, "float32")
    ndvi = np.full_like(nbr, np.nan) if pre else None
    rgbn = np.full((4, rgbn_grid["height"], rgbn_grid["width"]), np.nan, "float32")
    scenes = []
    for item in items:
        try:
            scl = _band(item, "SCL", token, grid)
            take = np.isnan(nbr) & np.isin(scl, stac.CLEAR_SCL)
            if rgbn_grid is not grid:
                scl = _band(item, "SCL", token, rgbn_grid)
            fill = np.isnan(rgbn[0]) & np.isin(scl, stac.CLEAR_SCL)
            if not take.any() and not fill.any():
                continue
            if take.any():
                nir = _band(item, "B08", token, grid)
                burn = _ratio(nir, _band(item, "B12", token, grid))
                take &= np.isfinite(burn)
                if pre:
                    vegetation = _ratio(nir, _band(item, "B04", token, grid))
                    ndvi[take] = vegetation[take]
                nbr[take] = burn[take]
            if fill.any():
                bands = np.stack([_band(item, key, token, rgbn_grid) for key in stac.SENTINEL2_BANDS[4]])
                fill &= np.isfinite(bands).all(axis=0)
                rgbn[:, fill] = bands[:, fill]
        except rasterio.errors.RasterioError:
            # GDAL errors can contain the asset's SAS token.
            warnings.warn(f"Unable to read Sentinel-2 scene {item['id']}", stacklevel=2)
            continue
        if take.any() or fill.any():
            scenes.append(
                {
                    "id": item["id"],
                    "acquired": stac.acquisition(item),
                    "cloud_pct": item["properties"]["eo:cloud_cover"],
                    "pixels": int(take.sum()),
                    "rgbn_pixels": int(fill.sum()),
                }
            )
        if np.isfinite(nbr).mean() >= 0.995 and np.isfinite(rgbn[0]).mean() >= 0.995:
            break
    if not np.isfinite(nbr).any():
        raise ValueError(f"No clear Sentinel-2 coverage during {window}")
    return nbr, ndvi, rgbn, scenes


# Longest side of display quick-looks; full-resolution data stays in the GeoTIFFs.
QUICKLOOK_PIXELS = 4096


def _save_png(path, pixels, alpha=None):
    """Write values in [0, 1] (bands last) as 8-bit RGB(A), block-averaged to the quick-look size."""
    step = max(1, math.ceil(max(pixels.shape[:2]) / QUICKLOOK_PIXELS))
    if step > 1:
        rows, cols = (n // step * step for n in pixels.shape[:2])
        with warnings.catch_warnings():
            # Blocks outside the observed area stay NaN and become transparent.
            warnings.simplefilter("ignore", RuntimeWarning)
            pixels = np.nanmean(
                pixels[:rows, :cols].reshape(rows // step, step, cols // step, step, -1), axis=(1, 3)
            )
        if alpha is not None:
            alpha = alpha[:rows:step, :cols:step]
    data = np.clip(np.nan_to_num(pixels) * 255, 0, 255).round().astype("uint8")
    if alpha is not None:
        data = np.dstack([data, np.where(alpha, 255, 0).astype("uint8")])
    Image.fromarray(data).save(path)
    return path.name


def _dnbr_colors(dnbr):
    """Regrowth green, unburned grey, then low, moderate-low, moderate-high and high severity."""
    palette = np.array(
        [[0.30, 0.62, 0.25], [0.72, 0.76, 0.72], [1.0, 0.93, 0.35], [1.0, 0.60, 0.15],
         [0.88, 0.18, 0.10], [0.50, 0.05, 0.45]]
    )
    index = np.digitize(np.nan_to_num(dnbr), [-0.1, 0.1, 0.27, 0.44, 0.66])
    return palette[index]


def _write_rgbn(path, rgbn, grid, scenes):
    with rasterio.open(
        path, "w", driver="GTiff", count=4, dtype="float32", nodata=np.nan, compress="deflate",
        predictor=3, tiled=True, blockxsize=256, blockysize=256, **grid,
    ) as dst:
        dst.write(rgbn)
        for i, band in enumerate(stac.SENTINEL2_BANDS[4], 1):
            dst.set_band_description(i, band)
        dst.update_tags(units="L2A surface reflectance", scenes=",".join(s["id"] for s in scenes))


def _quicklooks(folder, stage, rgbn):
    """True-colour and colour-infrared (NIR, red, green) views of a reflectance mosaic."""
    bands = np.moveaxis(rgbn, 0, -1)
    valid = np.isfinite(bands).all(axis=-1)
    return {
        f"s2_{stage}_rgb": _save_png(folder / f"s2_{stage}_rgb.png", display_reflectance(bands[..., :3]), valid),
        f"s2_{stage}_cir": _save_png(
            folder / f"s2_{stage}_cir.png", display_reflectance(bands[..., [3, 0, 1]]), valid
        ),
    }


def dnbr_severity(dnbr):
    """Key & Benson unscaled dNBR, retaining continuous variation within burn classes."""
    dnbr = np.asarray(dnbr)
    return np.where(dnbr < 0.1, 0, np.minimum(dnbr, 1)).astype("float32")


def dnbr_classes(dnbr):
    """Unburned, low, moderate-low, moderate-high and high. Unknown pixels stay NaN."""
    dnbr = np.asarray(dnbr)
    return np.select(
        [dnbr < 0.1, dnbr < 0.27, dnbr < 0.44, dnbr <= 0.66, dnbr > 0.66],
        [0, 1, 2, 3, 4],
        default=np.nan,
    )


def compute_dnbr_from_sentinel2(
    workspace, pre_window, post_window, grid_shape, transform, crs, *, perimeter=None
):
    """Write dNBR, RdNBR, both NBRs and pre-fire NDVI on a common grid. NaN means unknown."""
    grid, bbox = _grid(grid_shape, transform, crs)
    if date.fromisoformat(pre_window[1]) >= date.fromisoformat(post_window[0]):
        raise ValueError("Pre-fire and post-fire windows overlap or are reversed")
    with (
        session() as client,
        rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            GDAL_HTTP_MAX_RETRY="2",
            GDAL_HTTP_TIMEOUT="60",
        ),
    ):
        token = _token(client, "sentinel-2-l2a")
        fine = _native_grid(grid)
        pre, ndvi, rgbn_pre, before = _sentinel(
            client, token, bbox, grid, pre_window, pre=True, rgbn_grid=fine
        )
        post, _, rgbn_post, after = _sentinel(
            client, token, bbox, grid, post_window, pre=False, rgbn_grid=fine
        )
    dnbr = pre - post
    if not np.isfinite(dnbr).any():
        raise ValueError("Pre-fire and post-fire observations have no common clear pixels")
    rdnbr = np.divide(dnbr, np.sqrt(np.abs(pre)), out=np.full_like(pre, np.nan), where=pre != 0)
    mask = dnbr >= 0.1
    if perimeter is not None:
        polygon = transform_geom("EPSG:4326", crs, perimeter["geometry"])
        mask = geometry_mask([polygon], grid_shape, transform, invert=True)
        if not mask.any():
            raise ValueError("NIFC perimeter misses all project pixel centres")
    folder = workspace.root / "events/fire_truth"
    folder.mkdir(parents=True, exist_ok=True)
    bands = {
        "dnbr": dnbr,
        "rdnbr": rdnbr,
        "nbr_pre": pre,
        "nbr_post": post,
        "ndvi_pre": ndvi,
        "severity_class": dnbr_classes(dnbr),
    }
    with rasterio.open(
        folder / "dnbr.tif",
        "w",
        driver="GTiff",
        count=len(bands),
        dtype="float32",
        nodata=np.nan,
        compress="deflate",
        **grid,
    ) as dst:
        for i, (name, values) in enumerate(bands.items(), 1):
            dst.write(values, i)
            dst.set_band_description(i, name)
    np.save(folder / "severity_truth.npy", dnbr_severity(dnbr))
    np.save(folder / "perimeter_mask.npy", mask)
    _write_rgbn(folder / "s2_pre_rgbn.tif", rgbn_pre, fine, before)
    _write_rgbn(folder / "s2_post_rgbn.tif", rgbn_post, fine, after)
    quicklooks = {
        **_quicklooks(folder, "pre", rgbn_pre),
        **_quicklooks(folder, "post", rgbn_post),
        "s2_dnbr_vis": _save_png(folder / "s2_dnbr_vis.png", _dnbr_colors(dnbr), np.isfinite(dnbr)),
    }
    metadata = {
        "shape": grid_shape,
        "transform": list(transform)[:6],
        "crs": str(crs),
        "pre_window": pre_window,
        "post_window": post_window,
        "pre_scenes": before,
        "post_scenes": after,
        "coverage": float(np.isfinite(dnbr).mean()),
        "dnbr": "dnbr.tif",
        "bands": list(bands),
        "severity": "severity_truth.npy",
        "perimeter_mask": "perimeter_mask.npy",
        "s2_pre_rgbn": "s2_pre_rgbn.tif",
        "s2_post_rgbn": "s2_post_rgbn.tif",
        "s2_rgbn_bands": stac.SENTINEL2_BANDS[4],
        "s2_rgbn_grid_spacing_m": abs(fine["transform"].a),
        "quicklooks": quicklooks,
        "perimeter_source": "NIFC" if perimeter else "dNBR >= 0.1",
        "severity_thresholds": [0.1, 0.27, 0.44, 0.66],
    }
    if perimeter:
        save_json(folder / "perimeter.geojson", perimeter)
        metadata.update(perimeter="perimeter.geojson", incident=perimeter["properties"])
    save_json(folder / "fire_truth.json", metadata)
    return metadata


def fetch_mtbs_severity(workspace, year, grid_shape, transform, crs):
    """Save original annual MTBS CONUS thematic codes, nearest-neighbour resampled."""
    if not 1984 <= year <= 2018:
        return None
    grid, bbox = _grid(grid_shape, transform, crs)
    item_id = f"mtbs_severity_conus_{year}_30m"
    with session() as client, rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        item = next(stac.search(client, "mtbs", bbox, ids=item_id), None)
        if not item:
            return None
        try:
            data = _band(item, "burn-severity", _token(client, "mtbs"), grid)
        except rasterio.errors.RasterioError:
            raise ValueError(f"Cannot read {item_id}") from None
    folder = workspace.root / "events/fire_truth"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "mtbs_severity.npy", np.nan_to_num(data).astype("uint8"))
    return {"id": item["id"], "path": "mtbs_severity.npy"}


def _naip_png(path, png):
    """A display PNG of a NAIP mosaic's RGB DN, averaged down to the quick-look size."""
    with rasterio.open(path) as src:
        step = max(1, math.ceil(max(src.height, src.width) / QUICKLOOK_PIXELS))
        shape = (3, math.ceil(src.height / step), math.ceil(src.width / step))
        rgb = src.read([1, 2, 3], out_shape=shape, resampling=Resampling.average, out_dtype="float32")
    rgb = np.moveaxis(rgb, 0, -1)
    return _save_png(png, rgb / 255, np.isfinite(rgb).all(axis=-1))


def _naip(workspace, day, grid):
    # Keep the two aerial mosaics separate from the project's analysis inputs.
    target = SimpleNamespace(
        ingested=workspace.root / "events/fire_truth",
        grid=workspace.grid,
        crs=workspace.crs,
        utm_bounds=workspace.utm_bounds,
    )
    vegetation = {}
    with session() as client:
        items = stac.sources(client, "naip", workspace.config["bbox_wgs84"])
        result = {}
        for label, pre in (("naip_pre", True), ("naip_post", False)):
            selected = [
                f
                for f in items
                if stac.acquisition(f)[:10] != str(day)
                and (stac.acquisition(f)[:10] < str(day)) == pre
            ]
            selected.sort(key=stac.acquisition, reverse=pre)
            if selected:
                props = selected[0]["properties"]
                spacing = props.get("gsd") or abs(props["proj:transform"][0])
                result[label] = stac.mosaic(
                    target, client, label, selected, spacing, 4, required=False
                )
                if result[label]["scenes"]:
                    path = target.ingested / f"{label}.tif"
                    result[label]["path"] = path.name
                    result[label]["display"] = _naip_png(path, target.ingested / f"{label}_rgb.png")
                    # NAIP vintages may differ in resolution. Compare area-averaged
                    # RGBN counts on the same grid as dNBR, keeping both originals.
                    with (
                        rasterio.open(path) as src,
                        WarpedVRT(
                            src, **grid, resampling=Resampling.average, nodata=np.nan
                        ) as view,
                    ):
                        nir, red = view.read([4, 1])
                        vegetation[label] = _ratio(nir, red)
    if len(vegetation) == 2:
        change = vegetation["naip_pre"] - vegetation["naip_post"]
        np.save(target.ingested / "naip_ndvi_loss.npy", change)
        result["ndvi_pre_minus_post"] = "naip_ndvi_loss.npy"
    return result


def ingest_fire_truth(
    workspace, fire_name_or_preset, *, pre_window=None, post_window=None, naip=False, mtbs=True
):
    """Ingest a preset or named incident at 20 m, including independent perimeter truth."""
    preset = KNOWN_FIRES.get(fire_name_or_preset.lower(), {})
    feature = fetch_nifc_perimeter(
        preset.get("incident_name", fire_name_or_preset),
        workspace.config["bbox_wgs84"],
        year=int(preset["discovery_utc"][:4]) if preset else None,
    )
    props = feature["properties"]
    discovery = preset.get("discovery_utc") or props["discovery_utc"]
    if not discovery:
        raise ValueError("No NIFC discovery date for this incident")
    day = date.fromisoformat(discovery[:10])
    pre = (
        pre_window
        or preset.get("pre_window")
        or (str(day - timedelta(days=45)), str(day - timedelta(days=1)))
    )
    post = (
        post_window
        or preset.get("post_window")
        or (str(day + timedelta(days=30)), str(day + timedelta(days=75)))
    )
    if not date.fromisoformat(pre[1]) < day < date.fromisoformat(post[0]):
        raise ValueError("Acquisition windows must bracket the discovery date")
    west, south, east, north = workspace.utm_bounds(workspace.grid.bounds)
    shape = math.ceil((north - south) / 20), math.ceil((east - west) / 20)
    transform = from_origin(west, north, 20, 20)
    result = compute_dnbr_from_sentinel2(
        workspace, pre, post, shape, transform, workspace.crs, perimeter=feature
    )
    result.update(
        discovery_utc=discovery,
        preset=preset or None,
        ignition_lonlat=preset.get("ignition_lonlat")
        or [props.get("attr_InitialLongitude"), props.get("attr_InitialLatitude")],
    )
    if mtbs and (
        record := fetch_mtbs_severity(workspace, day.year, shape, transform, workspace.crs)
    ):
        result["mtbs"] = record
    if naip:
        grid, _ = _grid(shape, transform, workspace.crs)
        result["naip"] = _naip(workspace, day, grid)
    save_json(workspace.root / "events/fire_truth/fire_truth.json", result)
    return result
