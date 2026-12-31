"""Persistent workspace, local metric coordinates and native SDK discovery."""

import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

Bounds = tuple[float, float, float, float]


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def _source_roots():
    for start in (Path.cwd(), Path(__file__).resolve()):
        for parent in (start, *start.parents):
            if (parent / "include/sierra").is_dir() and (parent / "CMakeLists.txt").is_file():
                yield parent
                break


def _bins():
    if "SIERRA_PREFIX" in os.environ:
        yield Path(os.environ["SIERRA_PREFIX"]) / "bin"
    for name in ("sierra_sim", "sierra_tile", "sierra_render"):
        if path := shutil.which(name):
            yield Path(path).resolve().parent
    yield Path(sys.executable).parent
    yield Path(sys.argv[0]).resolve().parent
    for root in _source_roots():
        yield root / "build"


def find_binary(name="sierra_tile"):
    for folder in _bins():
        if exe := shutil.which(str(folder.resolve() / name)):
            return Path(exe)
    raise FileNotFoundError(
        f"Cannot find {name}. Set SIERRA_PREFIX or add the SDK bin directory to PATH."
    )


def find_knowledge(directory=None):
    explicit = directory or os.getenv("SIERRA_KNOWLEDGE_DIR")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if (
            not (path / "plants/species_index.json").is_file()
            and not (path / "materials/materials_index.json").is_file()
        ):
            raise ValueError(f"No Big Sky knowledge indexes under {path}")
        return path
    candidates = [b.parent / "share/bigsky/knowledge" for b in _bins()]
    candidates.extend(root / "knowledge" for root in _source_roots())
    return next((p.resolve() for p in candidates if p.is_dir()), None)


def _from_wgs84(crs):
    from pyproj import Transformer

    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


@dataclass(frozen=True)
class TileGrid:
    """Southwest indexed. Partial east and north tiles end at the project bounds."""

    bounds: Bounds
    tile_size: float = 512

    def __post_init__(self):
        w, s, e, n = self.bounds
        if not (e > w and n > s and 0 < self.tile_size < math.inf):
            raise ValueError("Invalid grid extent or tile size")

    @property
    def shape(self):
        w, s, e, n = self.bounds
        return math.ceil((e - w) / self.tile_size), math.ceil((n - s) / self.tile_size)

    def __iter__(self):
        nx, ny = self.shape
        for ty in range(ny):
            for tx in range(nx):
                yield tx, ty

    def tile_bounds(self, tx, ty) -> Bounds:
        nx, ny = self.shape
        if not (0 <= tx < nx and 0 <= ty < ny):
            raise ValueError(f"Tile {tx},{ty} outside {nx} by {ny} grid")
        w, s, e, n = self.bounds
        d = self.tile_size
        return w + tx * d, s + ty * d, min(e, w + (tx + 1) * d), min(n, s + (ty + 1) * d)


class ProjectWorkspace:
    def __init__(self, directory):
        self.root = Path(directory).expanduser().resolve()
        self.config = load_json(self.root / "project.json")
        self.grid = TileGrid(tuple(self.config["bounds_xy"]), self.config["tile_size_m"])
        self.crs = self.config["crs"]
        self.origin = self.config["origin_utm"]
        self.transformer = _from_wgs84(self.crs)
        self.ingested = self.root / "ingested"
        self.observations = self.root / "observations"
        self.tiles = self.root / "tiles"

    @classmethod
    def create(cls, directory, bbox, name=None, tile_size=512):
        root = Path(directory).expanduser().resolve()
        w, s, e, n = bbox
        if not (-180 <= w < e <= 180 and -80 <= s < n <= 84):
            raise ValueError("Expected west,south,east,north in WGS84 within UTM latitude limits")
        lon, lat = (w + e) / 2, (s + n) / 2
        crs = f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"
        trans = _from_wgs84(crs)
        x, y = trans.transform(lon, lat)
        left, bottom, right, top = trans.transform_bounds(w, s, e, n, errcheck=True)
        grid = TileGrid((left - x, bottom - y, right - x, top - y), tile_size)
        for folder in ("ingested", "observations", "tiles", "renders", "datasets"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        save_json(
            root / "project.json",
            {
                "schema_version": 1,
                "name": name or root.name,
                "bbox_wgs84": bbox,
                "origin_lon": lon,
                "origin_lat": lat,
                "origin_utm": [x, y],
                "crs": crs,
                "tile_size_m": tile_size,
                "bounds_xy": grid.bounds,
                "target_gsd_m": 0.30,
                "provenance": {},
            },
        )
        return cls(root)

    def project(self, lon, lat):
        x, y = self.transformer.transform(lon, lat, errcheck=True)
        return x - self.origin[0], y - self.origin[1]

    def soil(self, lon, lat):
        """Ingested SoilGrids profile at a WGS84 location, at native 250 m support."""
        from .soil import profile

        return profile(self, lon, lat)

    def utm_bounds(self, bounds):
        w, s, e, n = bounds
        x, y = self.origin
        return w + x, s + y, e + x, n + y

    def save(self):
        save_json(self.root / "project.json", self.config)

    def tile_path(self, tx, ty):
        return self.tiles / f"tile_{tx}_{ty}.json"
