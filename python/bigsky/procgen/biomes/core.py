"""What grows, stands and lies in each biome.

A ``BiomeSpec`` names the species of every stratum with their relative abundance. ``ecology.grow`` decides where each of
them ends up from its niche in the catalog, the light it needs and the ground it finds. ``LIFE`` holds how the
trees live: their tolerance of shade, their growth and the form they have while young.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..ground import GroundCover

CONIFER, BROADLEAF = "conifer_sapling_juvenile", "broadleaf_sapling_juvenile"


@dataclass(frozen=True)
class Life:
    """How a tree lives. ``juvenile`` is the plugin and species of its young form, where one exists."""

    shade: float  # tolerance of shade, 0 to 1
    growth: float  # height gained in full light, in metres a year
    spread: float  # typical distance from a parent to its seedlings, in metres
    juvenile: tuple[str, str] | None = None


LIFE = {
    "ponderosa_pine": Life(0.25, 0.42, 11, (CONIFER, "pine")),
    "lodgepole_pine": Life(0.12, 0.45, 13, (CONIFER, "pine")),
    "sugar_pine": Life(0.40, 0.50, 11, (CONIFER, "pine")),
    "alpine_krummholz_pine": Life(0.90, 0.16, 8, (CONIFER, "pine")),
    "eastern_white_pine": Life(0.45, 0.55, 13, (CONIFER, "pine")),
    "loblolly_pine": Life(0.20, 0.70, 13, (CONIFER, "pine")),
    "douglas_fir": Life(0.50, 0.55, 13, (CONIFER, "douglas_fir")),
    "white_fir": Life(0.80, 0.42, 10, (CONIFER, "fir")),
    "balsam_fir": Life(0.90, 0.32, 8, (CONIFER, "fir")),
    "incense_cedar": Life(0.65, 0.38, 10, (CONIFER, "hemlock")),
    "western_redcedar": Life(0.90, 0.42, 10, (CONIFER, "hemlock")),
    "eastern_hemlock": Life(0.95, 0.32, 9, (CONIFER, "hemlock")),
    "coast_redwood": Life(0.85, 0.70, 8, (CONIFER, "hemlock")),
    "black_spruce": Life(0.65, 0.20, 6, (CONIFER, "spruce")),
    "blue_spruce": Life(0.55, 0.32, 9, (CONIFER, "spruce")),
    "quaking_aspen": Life(0.08, 0.60, 6, (BROADLEAF, "birch")),
    "paper_birch": Life(0.15, 0.50, 13, (BROADLEAF, "birch")),
    "red_alder": Life(0.20, 0.75, 13, (BROADLEAF, "birch")),
    "black_cherry": Life(0.25, 0.55, 11, (BROADLEAF, "birch")),
    "sugar_maple": Life(0.95, 0.38, 9, (BROADLEAF, "maple")),
    "red_maple": Life(0.75, 0.48, 12, (BROADLEAF, "maple")),
    "sweetgum": Life(0.25, 0.55, 11, (BROADLEAF, "maple")),
    "tuliptree": Life(0.20, 0.75, 12, (BROADLEAF, "maple")),
    "american_beech": Life(0.95, 0.32, 6, (BROADLEAF, "beech")),
    "american_elm": Life(0.55, 0.50, 12, (BROADLEAF, "beech")),
    "white_oak": Life(0.45, 0.36, 9, (BROADLEAF, "oak")),
    "northern_red_oak": Life(0.50, 0.46, 9, (BROADLEAF, "oak")),
    "live_oak": Life(0.45, 0.28, 9, (BROADLEAF, "oak")),
    "eastern_cottonwood": Life(0.08, 0.90, 14, (BROADLEAF, "birch")),
    "bald_cypress": Life(0.45, 0.50, 9, (CONIFER, "hemlock")),
    "giant_sequoia": Life(0.30, 0.65, 16, (CONIFER, "fir")),
    "japanese_maple": Life(0.82, 0.28, 7, (BROADLEAF, "maple")),
    "weeping_willow": Life(0.12, 0.95, 10, (BROADLEAF, "birch")),
    # Culms sprout from the parent rhizome. Both these plugins support their own short form.
    "bamboo_grove": Life(0.64, 5.5, 3, ("bamboo_grove", "bamboo")),
    "mountain_mahogany_shrub": Life(0.28, 0.13, 5, ("mountain_mahogany_shrub", "mahogany")),
    "olive_tree": Life(0.30, 0.16, 9),
    "eucalyptus_gum": Life(0.15, 0.80, 11),
    "italian_cypress": Life(0.35, 0.30, 10),
    "acacia_umbrella_tree": Life(0.10, 0.28, 11),
    "tamarisk_saltcedar": Life(0.20, 0.35, 9),
    "western_juniper": Life(0.25, 0.14, 10),
    "pinyon_pine": Life(0.30, 0.14, 8, (CONIFER, "pine")),
    "mesquite_tree": Life(0.15, 0.20, 9),
    "joshua_tree": Life(0.20, 0.10, 9),
    "saguaro_cactus": Life(0.35, 0.10, 7),
}


@dataclass(frozen=True)
class Plant:
    """A shrub, fern or herb: plants per hectare on its best ground at full density, and the light it likes."""

    asset: str
    per_ha: float
    light: float  # share of open sky at its optimum
    size: tuple[float, float] = (0.65, 1.2)  # scale range
    spread: float = 0.30  # how far from that light it still grows
    clump_m: float = 9.0  # size of its patches
    params: dict = field(default_factory=dict)
    moisture: float | None = None  # optimum that replaces the one of the catalog
    herb: bool = False  # a plant of the floor, below the shrubs


@dataclass(frozen=True)
class BiomeSpec:
    """A biome as ``ecology.grow`` builds it. Trees are named with their share, stems count per hectare."""

    name: str
    terrain: str
    ground: GroundCover
    canopy: dict[str, float]
    plants: tuple[Plant, ...]
    # Beside water, by height above it: herbs at the edge, thickets over the bank, trees on the floodplain.
    edge: tuple[Plant, ...] = ()
    thicket: tuple[Plant, ...] = ()
    floodplain: dict[str, float] = field(default_factory=dict)
    rocks: dict[str, float] = field(default_factory=dict)
    rocks_per_ha: float = 1.2
    closure: float = 1.0  # leaf area of a closed stand, relative to a moist forest
    crown: float = 1.0  # width of a crown in the stand, relative to one grown in the open
    recruits: float = 900.0  # seedlings that establish in a decade on a hectare in full light
    veterans: float = 9.0  # survivors of the stand before this one
    gaps: float = 0.12  # share of ground too thin, wet or cold for trees at full density
    glades: float = 0.0  # long clearings a hectare, open from the fern floor to the sky
    grove_m: float = 34.0
    spacing: float = 0.03  # least distance between two trunks, relative to their height
    ages: float = 0.10  # how much the height of the stand varies from one cohort to the next
    storms: float = 3.0  # openings a hectare that wind makes over the life of the stand
    snags: float = 18.0
    logs: float = 62.0
    stature: dict[str, float] = field(default_factory=dict)  # full height relative to the catalog
    burn: bool = False


def _shrub(species: str, per_ha: float, light: float, **fields) -> Plant:
    return Plant("woodland_understory_shrub", per_ha, light, params={"species": species}, **fields)


def _thicket(species: str, per_ha: float, **fields) -> Plant:
    return Plant("riparian_alder_thicket", per_ha, 0.7, params={"species": species}, spread=0.5, **fields)


def _sedge(species: str, per_ha: float, **fields) -> Plant:
    return Plant("riparian_sedge_rush_clump", per_ha, 0.7, params={"species": species}, spread=0.5, clump_m=6.0, herb=True, **fields)
