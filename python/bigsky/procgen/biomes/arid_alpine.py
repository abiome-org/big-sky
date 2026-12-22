"""Open stands on exposed dry and cold ground."""

from ..ground import GroundCover
from .core import BiomeSpec, Plant, _sedge, _shrub, _thicket

DESERT = BiomeSpec(
    "desert_dunes_canyon", "arid_basin", GroundCover("sand", grass=0.06, cured=0.98, litter="sand", relief=0.05),
    {"pinyon_pine": 0.94, "western_juniper": 0.68, "saguaro_cactus": 0.45, "joshua_tree": 0.65},
    (
        Plant("creosote_bush", 410, 0.95, (0.45, 1.1), clump_m=19),
        Plant("big_sagebrush", 460, 0.91, (0.35, 0.94), clump_m=11),
        Plant("mountain_mahogany_shrub", 180, 0.85, (0.43, 1.08), clump_m=17),
        Plant("prickly_pear_cluster", 150, 0.87, (0.4, 0.85), herb=True),
    ),
    thicket=(Plant("sandbar_willow_thicket", 120, 0.84),),
    floodplain={"mesquite_tree": 1.0, "tamarisk_saltcedar": 0.6},
    rocks={"red_sandstone_hoodoo_butte": 1.0}, rocks_per_ha=0.6,
    closure=0.17, recruits=170, veterans=10, gaps=0.52, grove_m=32, storms=0.15, snags=1, logs=1,
)

ALPINE = BiomeSpec(
    "alpine_glacier_peaks", "mountain_ridge", GroundCover("granitic", grass=0.24, cured=0.5, moss=0.16, relief=0.13),
    {"alpine_krummholz_pine": 2.1, "blue_spruce": 0.76, "lodgepole_pine": 0.25},
    (
        Plant("mountain_mahogany_shrub", 280, 0.91, (0.31, 0.78), clump_m=13),
        _shrub("huckleberry", 550, 0.62, size=(0.3, 0.7), clump_m=7),
        _sedge("sedge", 860, size=(0.25, 0.65), moisture=0.64),
    ),
    edge=(_sedge("mixed", 4200),), thicket=(_thicket("willow", 320, size=(0.35, 0.62)),),
    floodplain={"blue_spruce": 1.0}, rocks={"glacial_erratic_boulder": 1.0, "granite_outcrop": 0.65},
    rocks_per_ha=3.2, closure=0.36, recruits=430, veterans=8, gaps=0.46, grove_m=29, storms=4.4, logs=15, snags=9,
    stature={"blue_spruce": 0.76, "lodgepole_pine": 0.69, "alpine_krummholz_pine": 1.2},
)
