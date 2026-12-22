"""Region and sky climate, window purpose, compiler ground profile and stand age."""

from dataclasses import dataclass

from .arid_alpine import ALPINE, DESERT
from .core import BiomeSpec
from .rainforests import CLOUD_FOREST, REDWOOD
from .wetlands import CYPRESS, RIPARIAN
from .woodlands import WOODLANDS


@dataclass(frozen=True)
class Preset:
    spec: BiomeSpec
    climate: str
    purpose: str
    ground_biome: str
    years: int = 80


_WOODS = {b.name: b for b in WOODLANDS}
_RECIPES = (
    Preset(_WOODS["montane_conifer"], "montane", "forest", "montane_conifer"),
    Preset(_WOODS["temperate_broadleaf"], "temperate", "forest", "temperate_broadleaf"),
    Preset(_WOODS["mediterranean_savanna"], "mediterranean", "forest", "mediterranean_savanna"),
    Preset(_WOODS["boreal_taiga"], "boreal", "forest", "boreal_taiga"),
    Preset(_WOODS["arid_chaparral"], "arid", "forest", "arid_chaparral"),
    Preset(_WOODS["post_wildfire_burn"], "montane", "forest", "post_wildfire_burn"),
    Preset(REDWOOD, "coastal", "forest", "montane_conifer", 160),
    Preset(CYPRESS, "river_valley", "floodplain", "riparian_valley", 105),
    Preset(CLOUD_FOREST, "montane", "forest", "temperate_broadleaf"),
    Preset(DESERT, "arid", "quarry", "arid_chaparral", 104),
    Preset(ALPINE, "montane", "ridge", "boreal_taiga", 96),
    Preset(RIPARIAN, "montane", "wetland", "riparian_valley"),
)
PRESETS = {p.spec.name: p for p in _RECIPES}
BIOMES = {p.spec.name: p.spec for p in _RECIPES}
CLIMATES = {name: preset.climate for name, preset in PRESETS.items()}
