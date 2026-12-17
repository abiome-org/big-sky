"""Project classified LAS/LAZ or remote 3DEP COPC returns onto the DEM grid."""

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.coords import disjoint_bounds
from rasterio.warp import transform_bounds

from . import stac


def _coordinates(header, dem):
    crs = header.parse_crs()
    if not crs:
        raise ValueError("Missing point cloud CRS")
    xy = crs.sub_crs_list[0] if crs.is_compound else crs
    transform = Transformer.from_crs(dem.crs, xy, always_xy=True)
    # LAS files without a vertical CRS conventionally express Z in the
    # projection's linear unit. Never treat angular degrees as height units.
    if not xy.is_projected and len(crs.axis_info) < 3:
        raise ValueError("A geographic point cloud requires a vertical CRS")
    return crs, transform, crs.axis_info[-1].unit_conversion_factor


def _accumulate(points, transform, z_unit, dem, dst, *, window=None):
    if not len(points):
        return 0
    x, y = transform.transform(np.asarray(points.x), np.asarray(points.y), direction="INVERSE")
    z = np.asarray(points.z) * z_unit
    col = np.floor((x - dem.transform.c) / dem.transform.a).astype(int)
    row = np.floor((y - dem.transform.f) / dem.transform.e).astype(int)
    valid = (row >= 0) & (col >= 0) & (row < dem.height) & (col < dem.width)
    valid &= (np.asarray(points.withheld) == 0) & ~np.isin(points.classification, [7, 18])
    if window is not None:
        valid &= (row >= window.row_off) & (row < window.row_off + window.height)
        valid &= (col >= window.col_off) & (col < window.col_off + window.width)
    if not valid.any():
        return 0
    row, col, z = row[valid], col[valid], z[valid]
    bare = np.asarray(points.classification)[valid] == 2
    # A local scan can be ordered by flight line and span many DEM blocks.
    # Reduce each block separately, retaining maxima across chunk boundaries.
    h, w = dem.block_shapes[0]
    across = (dem.width + w - 1) // w
    blocks = (row // h) * across + col // w
    added = 0
    for block in np.unique(blocks):
        win = dem.block_window(1, *divmod(int(block), across))
        selected = blocks == block
        r, c = row[selected] - win.row_off, col[selected] - win.col_off
        ground = dem.read(1, window=win)
        dz = (z[selected] - ground[r, c])[bare[selected]]
        dz = dz[np.isfinite(dz)]
        if len(dz) >= 32 and abs(np.median(dz)) > 3:
            raise ValueError("Point cloud and DEM elevations disagree by more than 3 m")
        top = dst.read(1, window=win)
        missing = ~np.isfinite(top)
        np.fmax.at(top, (r, c), z[selected])
        top[~np.isfinite(ground) | (top < ground - 3)] = np.nan
        added += int((missing & np.isfinite(top)).sum())
        dst.write(top, 1, window=win)
    return added


def _local(folder, dem, dst):
    import laspy

    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".las", ".laz"):
            continue
        with laspy.open(path) as reader:
            crs, transform, unit = _coordinates(reader.header, dem)
            bounds = transform.transform_bounds(*dem.bounds)
            if disjoint_bounds(bounds, (*reader.header.mins[:2], *reader.header.maxs[:2])):
                continue
            left, bottom, right, top = bounds
            pixels = 0
            for chunk in reader.chunk_iterator(1_000_000):
                keep = (
                    (chunk.x >= left) & (chunk.x <= right) & (chunk.y >= bottom) & (chunk.y <= top)
                )
                if keep.any():
                    pixels += _accumulate(chunk[keep], transform, unit, dem, dst)
            yield {
                "collection": "local",
                "id": str(path.resolve()),
                "pixels": pixels,
                "source_crs": crs.to_string(),
            }


def _remote(project, client, dem, dst):
    import fsspec
    from aiohttp import ClientError, ClientTimeout
    from laspy import CopcReader
    from laspy.copc import Bounds
    from laspy.errors import LaspyException

    surveys = {
        scene["id"].rsplit(f"-{layer}-", 1)[0]
        for layer, product in project.config["provenance"].get("3dep", {}).items()
        for scene in product["scenes"]
        if scene["collection"] == f"3dep-lidar-{layer}"
    }
    if not surveys:
        raise ValueError(
            "No matching 3DEP LiDAR survey. Supply georeferenced LAS/LAZ with --lidar-dir."
        )
    collection = "3dep-lidar-copc"
    items = stac.sources(client, collection, project.config["bbox_wgs84"])
    response = client.get(stac.API + "sas/v1/token/" + collection, timeout=30)
    response.raise_for_status()
    token = response.json()["token"]
    # Adjacent windows share octree nodes. Bound the cache and HTTP timeout.
    http = fsspec.filesystem("http", client_kwargs={"timeout": ClientTimeout(total=60)})
    for item in items:
        if item["properties"].get("3dep:usgs_id") not in surveys:
            continue
        extent = transform_bounds("EPSG:4326", project.crs, *item["bbox"])
        uri = item["assets"]["data"]["href"] + "?" + token
        try:
            with (
                http.open(
                    uri,
                    block_size=1024**2,
                    cache_type="blockcache",
                    cache_options={"maxblocks": 32},
                ) as stream,
                CopcReader.open(stream) as reader,
            ):
                crs, transform, unit = _coordinates(reader.header, dem)
                pixels = 0
                for _, win in dem.block_windows():
                    if disjoint_bounds(dem.window_bounds(win), extent):
                        continue
                    bounds = transform.transform_bounds(*dem.window_bounds(win))
                    points = reader.query(bounds=Bounds(np.array(bounds[:2]), np.array(bounds[2:])))
                    pixels += _accumulate(points, transform, unit, dem, dst, window=win)
        except (ClientError, OSError, LaspyException, ValueError) as error:
            # Signed URLs can occur in HTTP range errors.
            raise ValueError(f"Cannot read {item['id']} ({type(error).__name__})") from None
        if pixels:
            yield {
                "collection": collection,
                "id": item["id"],
                "acquired": stac.acquisition(item),
                "pixels": pixels,
                "source_crs": crs.to_string(),
            }


def ingest(project, client, folder=None):
    dest = project.ingested / "lidar_top.tif"
    tmp = dest.with_suffix(".partial.tif")
    if not (project.ingested / "dtm.tif").exists():
        raise ValueError("LiDAR requires the project ground grid. Ingest 3dep first.")
    try:
        with (
            rasterio.open(project.ingested / "dtm.tif") as dem,
            rasterio.open(
                tmp, "w+", **(dem.profile | {"dtype": "float32", "nodata": np.nan})
            ) as dst,
        ):
            scenes = list(
                _local(folder, dem, dst) if folder else _remote(project, client, dem, dst)
            )
            covered = sum(s["pixels"] for s in scenes)
            if not covered:
                raise ValueError("No usable LiDAR returns on the project grid")
            coverage = covered / (dst.width * dst.height)
            spacing = abs(dem.transform.a)
        tmp.replace(dest)
    except ImportError as error:
        raise ValueError("Install bigsky[lidar] to read point clouds") from error
    finally:
        tmp.unlink(missing_ok=True)
    return {"scenes": scenes, "grid_spacing_m": spacing, "coverage": coverage}
