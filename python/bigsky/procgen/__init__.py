"""Compose settlements, wild landscapes and forest clearings into native tiles."""

from .catalog import CATALOG, asset, by_category
from .composer import MODES, Scene, compose_scene, render_scene
from .forests import BIOMES, grow_forest
from .geometry import DENSITY_PRESETS, resolve_density
from .region import Region
from .settlements import CAMPS, PRESETS, build_camp
from .site import Site, VariantPool
from .terrain import ARCHETYPES, Terrain, synthesize

__all__ = [
    "ARCHETYPES", "BIOMES", "CAMPS", "CATALOG", "DENSITY_PRESETS", "MODES", "PRESETS", "Region", "Scene", "Site", "Terrain", "VariantPool",
    "asset", "build_camp", "by_category", "compose_scene", "grow_forest", "render_scene", "resolve_density", "synthesize",
]  # fmt: skip
