"""Mixed woodlands, open scrub and post-fire succession."""

from ..ground import GroundCover
from .core import BiomeSpec, Plant, _sedge, _shrub, _thicket

WOODLANDS = (
    BiomeSpec(
        "montane_conifer", "valley_bench", GroundCover("granitic", grass=0.5, cured=0.4, moss=0.2, relief=0.12),
        {"ponderosa_pine": 1.0, "douglas_fir": 1.0, "white_fir": 0.8, "lodgepole_pine": 0.6, "sugar_pine": 0.35, "incense_cedar": 0.6,
         "western_redcedar": 1.2, "quaking_aspen": 1.1, "alpine_krummholz_pine": 0.9},
        (
            _shrub("huckleberry", 760, 0.42), _shrub("salal", 800, 0.26), _shrub("elderberry", 170, 0.62, moisture=0.75),
            _shrub("hazel", 150, 0.55, moisture=0.6),
            Plant("mountain_mahogany_shrub", 175, 0.84, (0.4, 1.1), clump_m=16),
            Plant("greenleaf_manzanita", 420, 0.90), Plant("blackberry_bramble", 170, 0.80, moisture=0.55),
            Plant("sword_fern_cluster", 3800, 0.17, (0.55, 1.25), herb=True), Plant("fern_cluster", 1300, 0.45, (0.6, 1.2), herb=True),
        ),
        edge=(_sedge("mixed", 4400), _sedge("sedge", 2600)),
        thicket=(_thicket("alder", 550), _thicket("willow", 230), Plant("sandbar_willow_thicket", 70, 0.8, (0.6, 1.0), spread=0.5)),
        floodplain={"red_alder": 1.0, "western_redcedar": 0.9, "quaking_aspen": 0.6, "eastern_cottonwood": 0.45},
        rocks={"granite_outcrop": 1.0, "glacial_erratic_boulder": 0.9}, stature={"alpine_krummholz_pine": 1.5},
        closure=2.2, crown=0.8, recruits=1450, veterans=16, gaps=0.03, spacing=0.055, ages=0.17, snags=26, storms=3.4,
    ),
    BiomeSpec(
        "temperate_broadleaf", "rolling_hills", GroundCover("loam", grass=0.62, cured=0.05, moss=0.3, relief=0.10),
        {"white_oak": 0.8, "northern_red_oak": 0.6, "sugar_maple": 1.0, "red_maple": 0.8, "american_beech": 0.8, "tuliptree": 0.5,
         "sweetgum": 0.4, "paper_birch": 0.35, "eastern_hemlock": 0.6, "black_cherry": 0.3, "eastern_white_pine": 0.45},
        (
            _shrub("hazel", 420, 0.50), _shrub("rhododendron", 480, 0.24, clump_m=14.0), _shrub("elderberry", 230, 0.65, moisture=0.75),
            _shrub("huckleberry", 330, 0.48, moisture=0.4),
            Plant("blackberry_bramble", 330, 0.85),
            Plant("fern_cluster", 3000, 0.25, (0.6, 1.25), herb=True), Plant("sword_fern_cluster", 2600, 0.12, (0.55, 1.15), herb=True),
        ),
        edge=(_sedge("mixed", 4100), Plant("cattail_reed_bed", 260, 0.9, (0.5, 0.9), spread=0.4, clump_m=14.0, herb=True)),
        thicket=(_thicket("alder", 440), _thicket("willow", 310), Plant("sandbar_willow_thicket", 70, 0.8, (0.6, 1.0), spread=0.5)),
        floodplain={"eastern_cottonwood": 0.8, "red_maple": 0.8, "american_elm": 0.7},
        rocks={"glacial_erratic_boulder": 1.0}, rocks_per_ha=0.7, crown=0.80, recruits=850, veterans=6,
    ),
    BiomeSpec(
        "mediterranean_savanna", "coastal_terrace", GroundCover("clay", grass=0.8, cured=0.82, litter="loam", relief=0.07),
        {"live_oak": 1.0, "olive_tree": 0.55, "eucalyptus_gum": 0.4, "italian_cypress": 0.35, "acacia_umbrella_tree": 0.45},
        (
            Plant("big_sagebrush", 420, 0.90, clump_m=13.0), Plant("greenleaf_manzanita", 300, 0.85),
            Plant("fern_cluster", 670, 0.35, (0.4, 0.8), moisture=0.65, clump_m=6, herb=True),
            Plant("prickly_pear_cluster", 110, 0.95), Plant("blackberry_bramble", 90, 0.7, moisture=0.75),
            _shrub("elderberry", 80, 0.6, moisture=0.8),
        ),
        edge=(_sedge("rush", 3400), Plant("cattail_reed_bed", 300, 0.9, (0.5, 0.95), spread=0.4, clump_m=14.0, herb=True)),
        thicket=(_thicket("willow", 470), Plant("sandbar_willow_thicket", 90, 0.8, (0.6, 1.0), spread=0.5)),
        floodplain={"live_oak": 0.8, "eastern_cottonwood": 0.8},
        rocks={"karst_limestone_outcrop": 1.0},
        closure=0.34, recruits=230, veterans=5, gaps=0.38, grove_m=45, storms=0.8, snags=3, logs=6, stature={"olive_tree": 1.1},
    ),
    BiomeSpec(
        "boreal_taiga", "flat_plain", GroundCover("peat", grass=0.58, cured=0.3, moss=0.95, relief=0.16),
        {"black_spruce": 1.0, "balsam_fir": 0.6, "paper_birch": 0.45, "quaking_aspen": 0.3},
        (
            _shrub("huckleberry", 900, 0.55, size=(0.4, 0.8)), Plant("sandbar_willow_thicket", 90, 0.85, (0.35, 0.7), moisture=0.8),
            Plant("fern_cluster", 420, 0.40, (0.5, 0.9), herb=True), _sedge("sedge", 1330, size=(0.42, 0.85), moisture=0.66),
        ),
        edge=(_sedge("sedge", 4800), _sedge("rush", 2300)),
        thicket=(_thicket("alder", 520, size=(0.5, 0.85)), _thicket("willow", 310, size=(0.5, 0.85))),
        floodplain={"balsam_fir": 0.7, "paper_birch": 0.7},
        rocks={"glacial_erratic_boulder": 1.0},
        closure=0.72, recruits=1500, veterans=12, gaps=0.30, grove_m=26, storms=2.4, snags=26, logs=55,
        stature={"black_spruce": 0.85, "paper_birch": 0.75, "quaking_aspen": 0.8, "balsam_fir": 0.85},
    ),
    BiomeSpec(
        "arid_chaparral", "arid_basin", GroundCover("sand", grass=0.16, cured=0.95, litter="sand", relief=0.06),
        {"western_juniper": 0.6, "pinyon_pine": 0.3, "saguaro_cactus": 0.8, "joshua_tree": 0.7, "mesquite_tree": 0.7},
        (
            Plant("creosote_bush", 520, 0.95, clump_m=16.0), Plant("big_sagebrush", 560, 0.90, clump_m=12.0),
            Plant("prickly_pear_cluster", 240, 0.90, (0.45, 1.05), clump_m=7, herb=True),
            Plant("mountain_mahogany_shrub", 130, 0.85), Plant("greenleaf_manzanita", 180, 0.80),
        ),
        edge=(_sedge("rush", 2000),),
        thicket=(Plant("sandbar_willow_thicket", 150, 0.8, (0.6, 1.0), spread=0.5), _thicket("willow", 230)),
        floodplain={"mesquite_tree": 1.0, "tamarisk_saltcedar": 0.8, "eastern_cottonwood": 0.5},
        rocks={"red_sandstone_hoodoo_butte": 1.0}, rocks_per_ha=0.5,
        closure=0.16, recruits=150, veterans=8, gaps=0.35, grove_m=30, storms=0.2, snags=2, logs=3,
    ),
    BiomeSpec(
        "post_wildfire_burn", "mountain_ridge", GroundCover("granitic", grass=0.30, cured=0.6, relief=0.10),
        {"ponderosa_pine": 0.8, "douglas_fir": 1.0, "white_fir": 0.8, "lodgepole_pine": 0.8, "incense_cedar": 0.4},
        (
            Plant("mountain_mahogany_shrub", 135, 0.88, (0.3, 0.75)),
            Plant("greenleaf_manzanita", 520, 0.95, (0.4, 0.9)), _shrub("huckleberry", 300, 0.55),
            Plant("fern_cluster", 1700, 0.70, (0.5, 1.0), spread=0.45, herb=True), Plant("sword_fern_cluster", 1800, 0.30, (0.6, 1.1), herb=True),
        ),
        edge=(_sedge("mixed", 3700),),
        thicket=(_thicket("alder", 490), _thicket("willow", 230)),
        floodplain={"red_alder": 0.8, "quaking_aspen": 0.8, "western_redcedar": 0.6},
        rocks={"granite_outcrop": 1.0, "glacial_erratic_boulder": 0.5},
        veterans=7, storms=1.8, snags=30, logs=90, burn=True,
    ),
)  # fmt: skip
