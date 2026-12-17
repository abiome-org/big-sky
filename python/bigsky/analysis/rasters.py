"""Bounded-memory sampling of the project rasters onto common local grids."""

import math
from contextlib import ExitStack

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from scipy.ndimage import map_coordinates
from shapely import Polygon, STRtree, box


def expanded(bounds, margin):
    w, s, e, n = bounds
    return w - margin, s - margin, e + margin, n + margin


class Rasters(ExitStack):
    def __init__(self, project, buildings=()):
        super().__init__()
        self.project = project
        self.files = {}
        self.set_buildings(buildings)

    def set_buildings(self, buildings):
        self.polygons = [Polygon(f["footprint_xy"], f.get("holes_xy")) for f in buildings]
        self.index = STRtree(self.polygons)

    def __enter__(self):
        self.enter_context(rasterio.Env(GDAL_CACHEMAX=128 * 1024**2))
        for path in self.project.ingested.glob("*.tif"):
            if not path.name.endswith(".partial.tif"):
                self.files[path.stem] = self.enter_context(rasterio.open(path))
        return self

    @property
    def naip_gsd(self):
        metadata = self.project.config["provenance"].get("naip", {})
        spacing = metadata.get("grid_spacing_m", max(self.files["naip"].res))
        return min(1.0, max(0.25, spacing))

    @property
    def hag_is_envelope(self):
        product = self.project.config["provenance"].get("3dep", {}).get("hag") or {}
        return any(s["collection"] == "3dep-lidar-hag" for s in product.get("scenes", []))

    def sample(self, name, bounds, shape, *, nearest=False):
        source = self.files[name]
        window = window_from_bounds(*self.project.utm_bounds(bounds), transform=source.transform)
        rows, cols = shape
        # Read only the source block window plus the interpolation rim. Mapping
        # pixel centres explicitly also gives adjacent tiles identical DEM edges.
        x = window.col_off + (np.arange(cols) + 0.5) * window.width / cols
        y = window.row_off + (np.arange(rows) + 0.5) * window.height / rows
        x0 = max(0, math.floor(x[0]) - 1)
        y0 = max(0, math.floor(y[0]) - 1)
        x1 = min(source.width, math.ceil(x[-1]) + 1)
        y1 = min(source.height, math.ceil(y[-1]) + 1)
        if x1 <= x0 or y1 <= y0:
            return np.full(
                (*shape, source.count) if source.count > 1 else shape, np.nan, dtype="float32"
            )
        block = source.read(window=Window(x0, y0, x1 - x0, y1 - y0), out_dtype="float32")
        if nearest:
            # Keep native DN intact at the texture and roof sample locations.
            ix = np.clip(x.astype(int) - x0, 0, x1 - x0 - 1)
            iy = np.clip(y.astype(int) - y0, 0, y1 - y0 - 1)
            data = block[:, iy[:, None], ix]
        else:
            coords = np.meshgrid(y - y0 - 0.5, x - x0 - 0.5, indexing="ij")
            data = np.stack([map_coordinates(band, coords, order=1, mode="nearest") for band in block])
        data[:, :, (x < -1e-6) | (x > source.width + 1e-6)] = np.nan
        data[:, (y < -1e-6) | (y > source.height + 1e-6), :] = np.nan
        return data[0] if source.count == 1 else np.moveaxis(data, 0, -1)

    def mask(self, bounds, shape):
        features = [self.polygons[i] for i in self.index.query(box(*bounds))]
        if not features:
            return np.zeros(shape, bool)
        return rasterize(
            features, out_shape=shape, transform=from_bounds(*bounds, *shape[::-1])
        ).astype(bool)


class Patch:
    def __init__(self, rasters, bounds, spacing=1, *, shape=None):
        self.bounds = bounds
        w, s, e, n = bounds
        rows, cols = shape or (math.ceil((n - s) / spacing), math.ceil((e - w) / spacing))
        self.shape = (rows, cols)
        self.transform = from_bounds(*bounds, cols, rows)
        self.x = w + (np.arange(cols) + 0.5) * self.transform.a
        self.y = n + (np.arange(rows) + 0.5) * self.transform.e
        self.rasters = rasters

    def read(self, name, *, nearest=False):
        if name not in self.rasters.files:
            return np.full(self.shape, np.nan, dtype="float32")
        return self.rasters.sample(name, self.bounds, self.shape, nearest=nearest)

    def height(self, ground, *, canopy=False):
        """Height in this column, with coarse observations only where needed."""
        files = self.rasters.files
        if "lidar_top" in files:
            top = self.read("lidar_top", nearest=True) - ground
            if np.isfinite(top).all():
                return top
        surface = self.read("dsm") - ground
        if not canopy and "lidar_top" not in files and np.isfinite(surface).all():
            return surface
        height = self.read("hag")
        if canopy and self.rasters.hag_is_envelope:
            # 3DEP's raster HAG is a neighbourhood maximum. The co-gridded
            # DSM averages returns through the canopy. Treat its height as
            # the midpoint of a vertical column, capped at the observed top.
            both = np.isfinite(height) & np.isfinite(surface)
            height[both] = np.minimum(height[both], 2 * np.maximum(surface[both], 0))
        if canopy:
            surface = np.where(np.isfinite(height), height, surface)
        else:
            surface = np.where(np.isfinite(surface), surface, height)
        if "lidar_top" in files:
            surface = np.where(np.isfinite(top), top, surface)
        return surface
