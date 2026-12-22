"""Stand recipes, site selection and terrain-dependent features for wild country."""

from .core import BROADLEAF, CONIFER, LIFE, BiomeSpec, Life, Plant
from .landmarks import place_wild_landmarks
from .presets import BIOMES, CLIMATES, PRESETS, Preset

__all__ = [
    "BIOMES", "BROADLEAF", "CLIMATES", "CONIFER", "LIFE", "PRESETS", "BiomeSpec", "Life", "Plant", "Preset",
    "place_wild_landmarks",
]
