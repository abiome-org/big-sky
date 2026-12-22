"""Humid forests with a persistent fern layer under the main stand."""

from ..ground import GroundCover
from .core import BiomeSpec, Plant, _sedge, _shrub, _thicket

REDWOOD = BiomeSpec(
    "redwood_oldgrowth", "valley_bench", GroundCover("duff", grass=0.23, cured=0.12, moss=0.88, relief=0.14),
    {"coast_redwood": 3.8, "giant_sequoia": 0.52, "douglas_fir": 0.65, "western_redcedar": 0.85},
    (
        _shrub("salal", 1650, 0.22, clump_m=13),
        _shrub("rhododendron", 650, 0.31, size=(0.85, 1.65), clump_m=18),
        _shrub("huckleberry", 480, 0.45),
        # Fog keeps the ferns of the openings as wet as those under the trees.
        Plant("sword_fern_cluster", 9500, 0.25, (0.6, 1.45), spread=0.62, clump_m=6, herb=True),
        Plant("fern_cluster", 4200, 0.55, (0.5, 1.15), spread=0.5, herb=True),
    ),
    edge=(_sedge("mixed", 5700),),
    thicket=(_thicket("alder", 630), _thicket("willow", 190)),
    floodplain={"red_alder": 1.8, "coast_redwood": 1.35, "western_redcedar": 0.7},
    rocks={"glacial_erratic_boulder": 1.0}, rocks_per_ha=2.1,
    closure=1.2, crown=0.82, recruits=780, veterans=24, gaps=0.09, glades=1.2, grove_m=49, spacing=0.1, ages=0.15,
    storms=2.2, snags=27, logs=105, stature={"coast_redwood": 1.85, "giant_sequoia": 1.25, "douglas_fir": 1.24},
)

# Bamboo and Japanese maple occupy the humid hollows between these canopy trees.
CLOUD_FOREST = BiomeSpec(
    "bamboo_cloud_forest", "rolling_hills", GroundCover("duff", grass=0.37, cured=0.04, moss=0.96, relief=0.13),
    {"red_alder": 1.4, "eastern_white_pine": 0.65, "red_maple": 1.2, "eastern_hemlock": 0.6},
    (
        _shrub("rhododendron", 950, 0.26, size=(0.6, 1.6), clump_m=15),
        _shrub("elderberry", 380, 0.55, moisture=0.68),
        Plant("sword_fern_cluster", 4700, 0.19, (0.5, 1.45), spread=0.38, herb=True),
        Plant("fern_cluster", 3400, 0.37, (0.45, 1.3), clump_m=6, herb=True),
    ),
    edge=(_sedge("rush", 5100),),
    thicket=(_thicket("alder", 690),),
    floodplain={"red_alder": 1.7, "red_maple": 0.72},
    rocks={"glacial_erratic_boulder": 1.0, "granite_outcrop": 0.35}, rocks_per_ha=3.7,
    closure=0.86, crown=0.87, recruits=820, veterans=11, gaps=0.18, grove_m=24, storms=4, logs=73,
)
