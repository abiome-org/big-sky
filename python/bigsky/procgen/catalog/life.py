"""Footprint envelopes over 512 seeds, including the largest groups, in metres.

Individuals face +X. The seated figure's origin lies under the hips. The bird
footprint is for perched pigeons. Flying birds occupy a separate altitude.
"""

from . import Asset, define

ASSETS: dict[str, Asset] = {
    a.name: a
    for a in (
        define("life_birds_flock", "animal", 0.409, 1.951, 0.232, 0.000, 0.000),
        define("life_cattle_herd", "animal", 3.971, 5.272, 1.617, 0.049, -0.043, max_slope_deg=2),
        define("life_conversing_group", "person", 1.779, 1.782, 1.919, 0.001, 0.007, max_slope_deg=4),
        define("life_field_worker", "person", 0.591, 1.076, 1.917, 0.036, -0.001),
        define("life_goat_herd", "animal", 2.580, 3.842, 1.201, 0.025, -0.003, max_slope_deg=3),
        define("life_guard_personnel", "person", 0.499, 0.780, 1.917, 0.059, 0.001),
        define("life_market_vendor", "person", 0.817, 0.779, 1.877, 0.147, -0.001),
        define("life_pedestrian_walker", "person", 0.942, 0.651, 1.866, 0.054, 0.000),
        define("life_poultry_flock", "animal", 2.516, 2.327, 0.647, -0.053, -0.048, max_slope_deg=3),
        define("life_seated_person", "person", 0.779, 0.621, 1.360, 0.248, 0.001),
        define("life_village_dog", "animal", 1.356, 0.349, 0.819, 0.000, 0.001, max_slope_deg=6),
    )
}
