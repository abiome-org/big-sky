"""Household goods, tools, stores and refuse: what people leave around a home, a tap or a workshop.

``ASSETS`` maps each plugin in ``assets_src`` to its entry, and the package merges it into ``CATALOG``.
``dressing.py`` decides where they go.
"""

from . import Asset, define

# Width, depth and height in metres, then the offset of the footprint's centre from the origin. The +Y side faces
# whoever uses a thing and the -Y side the wall it stands against. Measured over the variants that dressing draws.
_LYING = """
    jerrycan_water_cluster 1.63 1.52 0.42 0.12 -0.04
    plastic_bucket_basin_set 1.58 1.53 0.37 -0.01 -0.02
    monobloc_chair_table_set 2.43 2.38 1 -0.01 -0.08
    laundry_tub_drying_rack 4.88 1.33 1.87 0 0.48
    doorstep_shoes_sandals 1.54 0.69 0.15 0.04 0.05
    charcoal_brazier_pots 1.72 1.39 0.53 0.21 0.11
    gas_cylinder_bottles 1.12 1.06 1.27 0 0.01
    concrete_washing_slab 2.95 1.88 0.56 0.02 0
    coiled_water_hose_reel 3.36 2.46 0.94 0.31 0.91
    plastic_water_tanks_pair 3.03 1.44 1.72 -0.16 0.04
    wooden_handcart_barrow 2.56 1.2 1.25 0.38 0
    commuter_bicycle_parked 1.8 0.74 1 0.01 -0.16
    commuter_motorcycle_parked 1.99 0.91 1.33 -0.02 0.13
    stacked_produce_sacks 2.77 1.32 0.71 0.4 0.11
    wooden_market_crates 2.29 0.97 0.71 0.27 0.01
    street_shop_goods_rack 1.68 0.96 1.63 0.06 0.23
    hand_painted_shop_sign 1.35 0.44 2.07 -0.02 0
    roadside_tire_repair_rack 3.99 1.32 1.75 -0.11 0.29
    scrap_tire_pile 3.23 2.49 1.08 0.2 0.22
    stacked_brick_block_pile 2.59 1.78 1.13 0.49 0.03
    dumped_sand_gravel_heap 4.64 4.59 1.77 0.01 0.02
    bundled_rebar_steel 4.63 1.96 0.18 -0.02 0.42
    stacked_corrugated_sheets 2.68 1.04 0.36 0.09 0
    broken_concrete_rubble 3.22 3.14 0.7 0 -0.02
    plastic_refuse_scatter 3.31 1.73 0.14 -0.01 0.16
    open_rubbish_heap 4.59 4.11 0.91 0.04 -0.07
    steel_burn_barrel_drum 2.01 1.7 1.15 -0.19 0.32
    steel_wheelbarrow_tools 1.78 1.33 0.79 0 0.33
    stacked_wood_pallets 1.44 1.33 1.29 -0.01 0.16
    military_ammo_ration_cases 1.4 1.41 0.86 0.05 0.3
    field_cable_drum_spool 1.82 0.95 1.09 0.36 0.2
    sandbag_bunker_revetment 3.88 2.99 1.1 0 0.36
    portable_field_generator 1.81 1.2 0.58 -0.16 0.31
    steel_fuel_drum_rack 2.79 1.33 1.66 0.65 0.12
"""
# These stand upright whatever the ground does.
_PLUMB = """
    communal_tap_stand 2.69 1.26 1 -0.31 0
    elevated_water_tank_stand 1.74 1.7 4.32 0.02 0
    street_trash_bin_drum 2.01 1.79 1.19 0.05 0.04
    timber_extension_ladder 0.54 0.87 3.18 0 -0.39
    camouflage_net_canopy 8.52 7.62 2.57 -0.01 0.32
    pit_latrine_privacy_booth 2.42 2.43 2.79 0.44 0.39
"""
# Steepest ground for what would tip over or run away, in degrees.
_SLOPES = {
    "communal_tap_stand": 12, "elevated_water_tank_stand": 9, "plastic_water_tanks_pair": 8, "camouflage_net_canopy": 14,
    "commuter_bicycle_parked": 14, "commuter_motorcycle_parked": 12, "wooden_handcart_barrow": 14, "street_shop_goods_rack": 10,
    "gas_cylinder_bottles": 14, "roadside_tire_repair_rack": 14, "steel_fuel_drum_rack": 12, "field_cable_drum_spool": 10,
}  # fmt: skip


def _entries(table: str, align: bool):
    for row in table.strip().splitlines():
        name, *numbers = row.split()
        fields = {"max_slope_deg": _SLOPES[name]} if name in _SLOPES else {}
        # A cubicle has a floor, so it needs a level pad as other sanitation does.
        category = "sanitation" if name == "pit_latrine_privacy_booth" else "goods"
        yield name, define(name, category, *map(float, numbers), align=align, **fields)


ASSETS: dict[str, Asset] = dict([*_entries(_LYING, True), *_entries(_PLUMB, False)])
