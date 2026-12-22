"""Floodplain succession from reed beds to galleries and dry terrace woodland."""

from ..ground import GroundCover
from .core import BiomeSpec, Plant, _sedge, _shrub, _thicket

CYPRESS = BiomeSpec(
    "southern_cypress_swamp", "valley_bench", GroundCover("peat", grass=0.54, cured=0.18, moss=0.72, relief=0.15),
    {"bald_cypress": 2.3, "loblolly_pine": 1.55, "eastern_white_pine": 0.38, "sweetgum": 0.85},
    (
        _sedge("mixed", 1500, moisture=0.86, size=(0.5, 1.05)),
        Plant("cattail_reed_bed", 300, 0.8, (0.45, 0.95), moisture=0.92, clump_m=11, herb=True),
        Plant("fern_cluster", 7200, 0.29, (0.55, 1.35), clump_m=5, herb=True),
        Plant("sword_fern_cluster", 2600, 0.22, (0.5, 1.1), clump_m=6, herb=True),
        _shrub("elderberry", 540, 0.62, moisture=0.78),
        _shrub("huckleberry", 620, 0.48, clump_m=14),
    ),
    edge=(_sedge("rush", 6100), Plant("cattail_reed_bed", 1200, 0.85, (0.55, 1.12), clump_m=9, herb=True)),
    thicket=(_thicket("willow", 480), Plant("sandbar_willow_thicket", 240, 0.75)),
    floodplain={"bald_cypress": 3.6, "weeping_willow": 0.75, "sweetgum": 0.55},
    rocks_per_ha=0, closure=1.05, crown=0.76, recruits=1250, gaps=0.12, grove_m=31, spacing=0.12, ages=0.15,
    storms=4.2, logs=96, snags=24,
)

RIPARIAN = BiomeSpec(
    "riparian_wetland", "valley_bench", GroundCover("loam", grass=0.9, cured=0.12, moss=0.44, relief=0.09),
    {"blue_spruce": 0.60, "eastern_white_pine": 0.52, "red_alder": 1.1, "eastern_cottonwood": 0.85},
    (
        _sedge("sedge", 5200, moisture=0.68, size=(0.38, 0.9)),
        Plant("fern_cluster", 1700, 0.36, herb=True),
        Plant("blackberry_bramble", 350, 0.78, moisture=0.64),
        _shrub("elderberry", 420, 0.6, moisture=0.66),
    ),
    edge=(_sedge("mixed", 6800), _sedge("rush", 3900), Plant("cattail_reed_bed", 780, 0.9, (0.45, 0.88), herb=True)),
    thicket=(_thicket("alder", 920), Plant("sandbar_willow_thicket", 470, 0.81, (0.45, 1.08), spread=0.5)),
    floodplain={"red_alder": 1.65, "eastern_cottonwood": 1.6, "weeping_willow": 0.7, "blue_spruce": 0.35},
    rocks={"glacial_erratic_boulder": 1.0}, rocks_per_ha=1.8, closure=0.63, crown=0.8,
    recruits=800, veterans=7, gaps=0.37, grove_m=39, storms=3.8, logs=56,
)
