"""Footprints, siting rules and ecology for every Big Sky asset plugin.

The compiler knows a plugin's exact bounds only once it runs. Layout needs them
earlier, and needs the solid object rather than the ground patch many assets
carry, so both are recorded here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Per category: name, width, depth and height in metres, then the offset of the footprint's centre
# from the asset origin where it is not negligible. Widths run along the asset's X axis. Measured from
# vertices more than 0.35 m above grade with `site_context`, `parking_pad` and `apron` at zero.
_TABLE = {
    "shelter": """
        campsite_tent_firepit_pad 9 8 1.5
        construction_site_trailer 13.9 6.1 5.3 0.7 1.3
        corrugated_tin_shack 5.2 4.7 3.6
        incident_command_tent_hub 14.4 11.6 2.8
        manufactured_mobile_home 18.3 8.2 4.6 0 0.8
        quonset_hut 7.9 12.3 5 0 0.1
        refugee_relief_tent_cluster 6.7 8.9 2.4
        yurt_camp_dwelling 8.4 9.7 4.8 0 0.6
    """,
    "dwelling": """
        a_frame_cabin 8.6 11.4 8.2 0 1.6
        adobe_pueblo_house 13.4 10.2 7.3
        alpine_timber_chalet 12.1 11.4 9.1 0 0.4
        brick_townhouse_row 18.2 12.8 12.5 0 1.1
        cape_cod_cottage 10.9 9.2 8.2 0 -0.5
        colonial_two_story_house 13 11.5 10.9 0 0.4
        courtyard_apartment_complex 25.4 21.4 7.2
        japanese_machiya_house 8 12.1 7.8 0 0.1
        log_cabin 10.2 9.5 6.9 -0.1 1
        mediterranean_stone_house 12.7 9 8.3 0 0.1
        midrise_residential_tower 29 19.5 24.9 0 0.3
        modern_flat_roof_home 17 12.6 7.6 0 0.2
        ranch_house 18.6 10.6 5.5 0 0.7
        roadside_motel_block 35.9 19.5 7.1 -0.7 3
        spanish_stucco_villa 15.4 12.3 9.6 0 1.6
        suburban_craftsman 13.5 14.6 7.9 0 1.7
        suburban_duplex_house 17.2 11.2 8
        three_story_apartment_block 28.5 13.8 10.8
        victorian_gable_house 13.9 13.8 13.9 0.4 1.6
        weathered_brick_house 9.8 9.5 7.1 0 0.8
    """,
    "outbuilding": """
        backyard_garden_shed 4 3.7 3.3 0 0.2
        backyard_wooden_deck_pergola 6.2 5.6 3 0 0.4
        bus_transit_shelter 6.8 2.1 3 0.1 -0.3
        concrete_bandstand_pavilion 10.8 17.3 10.3 0 3.2
        detached_two_car_garage 8.2 7.9 4.8 0 0.1
        gambrel_red_barn 13.1 18.6 13.4 0.5 0.9
        picnic_table_shelter_pavilion 9.6 6.5 4 -0.5 0
        pole_barn_equipment_shed 22.3 12.1 6.9 0.7 -0.1
        residential_greenhouse 5.9 3.9 3.1 0.1 0.3
    """,
    "civic": """
        astronomical_observatory_dome 21.2 18.7 12.2 -0.1 -0.5
        baseball_dugout_bleachers 14.3 4.8 2.7 -0.1 -0.8
        big_box_retail_store 49 41 10 0 2.5
        cemetery_mausoleum_plot 11.9 12.4 6
        commercial_glass_greenhouse 14.4 31.5 4.9 -0.1 0.9
        commercial_modular 18.2 14.7 9.7 0 0.8
        community_church_steeple 19.3 24.7 26.9 -0.6 1.2
        concrete_brutalist_office 26.9 22.6 24.4 -0.4 2.2
        corner_brick_shopfront 16.3 14.9 10.2 -0.2 0.8
        county_courthouse 25.3 24.1 24 0 3.4
        drive_thru_restaurant 24.1 17.5 6.5 1.3 -0.6
        elementary_school_wing 34.1 22.6 6.5 0 4.6
        gas_station_canopy 21.3 16.6 5.2 1.6 0.2
        glass_curtain_office_tower 29 27.8 48.1 0 2.4
        highway_toll_plaza_booth 14 7.4 6.5 0 0.7
        historic_masonry_midrise 25.2 20.4 27.2 1.4 0.8
        inground_swimming_pool 12 8 1.5 0 -1
        multilevel_parking_garage 34.7 21.5 14.9 0 0.4
        municipal_library 27.5 27.6 9.4 -0.2 3.8
        pedestrian_plaza_fountain 5.9 5.9 2.8
        playground_structure 7.6 5.6 4.1 0.4 -0.3
        regional_hospital_wing 33.8 25.4 22.7 -0.3 3.8
        soccer_goal_pitch_corner 10 3 2.6 0 -2.3
        stone_lighthouse_tower 28.6 20 24 0 -1.6
        strip_mall_storefront 34.2 16.3 6.9 0 1.4
        suburban_fire_station 23.3 25.5 15.8 0.5 2.7
        tennis_court_enclosure 34.9 19.6 9.1
    """,
    "industrial": """
        aeration_treatment_basin 29.5 10.3 6 1.8 0
        aggregate_rock_crusher_plant 16.2 7.8 6.8
        anaerobic_digester_dome 25.9 15.3 13.7 0.4 0.5
        bulk_port_ship_loader 37.4 31.7 21.3 0 -1
        chemical_tank_farm_bund 16.7 13.6 9 0.3 0.8
        circular_clarifier_basin 18.7 19.9 4.5 0 -0.6
        coal_ash_conveyor_gallery 37.5 7.4 16.6 -3.1 0.4
        combined_cycle_turbine_hall 59.9 28.7 28.1 10.9 4.9
        compressor_station_skid 13.9 8.1 7.8
        concrete_batching_plant 19.4 13 14.8 0.2 1.5
        floating_roof_oil_tank 34 34.9 14.3 0 0.5
        gas_flare_stack_boom 11.9 7 28 -3 -0.4
        geothermal_wellhead_separator 37 20.1 10.2 -1 -1.8
        hyperbolic_cooling_tower 53.1 49.4 56.9 -3.1 1.2
        industrial_smokestack_chimney 17.7 9.5 44 -5.1 1
        industrial_warehouse_silo 36.8 24.7 13.6 7.1 -4.9
        loading_dock_leveler_bay 18.1 9 8.7 0 -2.5
        marine_loading_arm_manifold 12.3 18.7 14.3 0.1 -1.9
        mine_portal_timber_adit 14.6 22.2 7.9 0.1 -1.3
        mining_headframe_hoist_tower 30.9 7.8 26.1 6.8 0
        nodding_donkey_pumpjack 10.4 4.1 6.8 0.8 -0.7
        oil_drilling_derrick_rig 23.3 32 38 -0.5 4.6
        pipe_rack_bridge_segment 18.1 6.1 8.1
        radial_aggregate_stacker_conveyor 34.6 14 9 4.8 0
        refinery_distillation_column 11.5 8.2 32.8 0.2 -0.8
        rubber_tired_gantry_rtg 27.3 28.3 18.5 0 -5.1
        sawmill_timber_kiln_shed 28.8 20.7 11.9 -0.9 1.5
        ship_to_shore_gantry_crane 56.1 95.2 55.2 -4.7 1.2
        small_hydro_penstock_powerhouse 48.2 35.1 11.1 -8.3 5.6
        spherical_lpg_hortonsphere 14.9 16.7 17.6 -1.1 1.4
        steel_building_frame_wip 24.8 20.3 13.2 1.7 0.9
        steel_mill_gantry_bay 27 14.5 12.1 -0.5 0
        tower_crane_construction 44.3 20.8 36.7 10.3 4.5
        tubular_facade_scaffolding 15.9 3.9 10 0.7 -0.5
        wellhead_christmas_tree_pad 10.6 8.6 4.7
    """,
    "farm": """
        agricultural_windpump_mill 4.1 6 10.9 0.6 0
        apiary_beehive_cluster 5.9 2.9 1.3 0.2 -0.2
        center_pivot_irrigation_span 50 5 4.9
        commercial_poultry_house 17.7 43 6.8 -1.5 0.3
        concrete_stave_silo 7.8 6.4 19.2 -1 0.4
        cornfield_stalk_patch 5.3 5.1 2.5
        corrugated_grain_bin_cluster 31.2 15.1 17.3 -0.2 2.9
        country_grain_elevator 26.5 23.6 28.2 0.8 4.5
        dairy_milking_parlor 36 19.7 6.8 -1.5 2.2
        hay_bale_stack_covered 14.2 8 4.2 1 1
        lavender_row_strip 9.4 4.4 0.9
        livestock_corral_chute 12.6 9.8 2.7 0.5 0.2
        orchard_wind_machine_fan 6.9 2.3 11.6 -0.8 0
        poly_rainwater_cistern 6.4 4.1 3.3 0 0.3
        silage_bunker_trench 9.9 17.3 4.2
        stock_watering_trough_tank 6.1 3.6 2.5 1.2 0
        vineyard_trellis_row 12.6 0.8 2.2
        wheat_crop_patch 4.4 4.3 0.7
    """,
    "utility": """
        backup_diesel_generator_enclosure 11.1 4.7 5.8 0.5 0.1
        ev_fast_charging_station 11.6 4.8 3.8 0 -1.3
        fire_hydrant_curb_assembly 1.4 0.6 2.4 -0.5 0.1
        ground_mount_solar_tracker 19.5 2.1 2.3 0.6 0.1
        horizontal_propane_bullet_tank 19.9 13.6 7.2
        lattice_deadend_tower 20 30 34.1 0 -7.3
        municipal_elevated_water_tower 20.9 20.9 34
        municipal_manhole_valve_vault 4.3 3.4 1.2
        pad_mounted_transformer_box 4.2 3.3 1.5
        parking_lot_solar_carport 15 9.4 3.6
        propane_cage_exchange_rack 3.9 1.8 2.1 0 0.3
        rooftop_cooling_tower_bank 8.1 4.7 4.2
        rooftop_hvac_mechanical_penthouse 9.6 8.2 3.3 0 0.3
        rooftop_solar_pv_array 14.1 10.1 1.5
        rooftop_water_tank_wood 4.5 4.7 9
        steel_monopole_transmission 9 9 32.8
        storm_drain_curb_inlet 4.5 3.7 0.2
        stormwater_detention_outfall 38 22.5 3.6 0 -4.8
        substation_breaker_bay 16.4 9.9 10 -1.1 0.4
        substation_power_transformer 6.8 4 6
        transmission_pylon 14 14 30.5
        utility_battery_bess_container 23.1 13.4 5.7
        utility_pole_assembly 4.7 5.3 12.5 -1.2 1.4
        utility_wind_turbine 77.3 24.4 108.5 4.6 4.5
    """,
    "comms": """
        airport_radar_radome_tower 16.6 13.4 23.9 -1.9 0.5
        automated_weather_station_asos 8.3 3.4 11.2 -0.1 -0.3
        cellular_monopole_tower 10.5 10.5 33.7
        doppler_weather_radar_dome 14.2 16.9 30.1 0.8 -2.2
        fire_lookout_tower 18.3 18.1 17.4 0.3 -0.9
        guyed_broadcast_mast 45.7 39.6 49.9 0 -5.8
        microwave_relay_hut_tower 51.9 64.2 23.7 7.9 1.2
        mobile_cell_cow_trailer 8.3 6.2 16 0.2 0
        parabolic_satcom_dish_large 11.4 12.1 12.6 -0.8 0.6
        phased_array_radar_facility 24.2 22.7 19.3 0 0.7
        seismic_monitoring_vault 3.7 3.4 3.6
        self_supporting_lattice_telecom 12.9 11.7 40.1
        solar_wildfire_camera_mast 10.3 7.9 12.2 -1 1.7
        stealth_monopine_cell_tower 8.3 8.4 25.8
        stream_gauge_stilling_well 3.9 2.6 4.6
        vor_dme_navigation_beacon 14.3 14.8 8.2 0.2 -0.1
        vsat_rooftop_dish_assembly 4.1 3.9 3.6 0.5 0.5
    """,
    "sanitation": """
        commercial_front_load_dumpster 4.6 2 1.8
        commercial_trash_compactor_corral 7.1 6.8 2.9 0 0.9
        portable_site_toilet_bank 5.8 1.7 2.7
        roll_off_construction_dumpster 6.6 2.5 2.6
    """,
    "lighting": """
        cobra_head_streetlight_pole 3.2 6.6 10.7 -0.1 0
        high_mast_interchange_light 3.3 3.3 29.4
        ornamental_downtown_lamp_post 1.5 0.4 5
        portable_light_tower_trailer 3.7 2.4 6.6 0.6 0.1
        solar_flashing_crosswalk_beacon 0.8 0.5 3.9
    """,
    "storage": """
        bulk_liquid_iso_tank_container 2.4 6.2 2.6
        concrete_rebar_footing_cage 11.9 7.7 2.5
        gravel_stockpile_mound 14.5 13.2 5.1 -0.3 0.1
        intermodal_shipping_container 2.5 12.2 2.6
        palletized_freight_yard_stack 6.4 4.5 2.7
        scrap_metal_yard_bale_pile 10 7.5 3.7 0 -0.3
        stacked_cable_reel_spools 7 4.1 2.4
        stacked_container_bay 8.6 12.3 7.8
        stacked_cordwood_pile 3.5 1.2 1.4
        stacked_lumber_pipe_laydown 9.7 7.6 2.2
    """,
    "security": """
        chain_link_razor_fence_section 16.5 3.5 3.1 0.2 -1.3
        concrete_t_wall_blast_barrier 16 0.8 3.6
        flood_sandbag_levee_wall 12.9 4.9 1.8 0.1 1.2
        hardened_aircraft_shelter 33.5 36.3 10.2 0 -2.3
        hesco_bastion_barrier_wall 14.5 1.8 3.7 0.2 0
        jersey_concrete_barrier_row 16.1 0.4 0.9
        military_checkpoint_gatehouse 13.6 19.8 6.4 0.4 5.3
        perimeter_security_watchtower 10.1 10.1 11.1 -0.4 -0.5
    """,
    "fence": """
        barbed_wire_fence_section 15.8 2.6 1.5 0 -1.3
        boxwood_hedge_section 4.2 1.3 1.4
        gabion_wire_retaining_wall 21.6 10.2 3.3 0 -5
        highway_sound_barrier_wall 18 0.3 4.2
        privacy_wood_fence_section 12.1 0.3 1.9
        split_rail_ranch_fence 15 0.4 1.4
        steel_bollards_curb_ramp 9 5 1.2 0 -1
        stone_retaining_wall_segment 17 9.1 1.8 0 -4.5
        w_beam_steel_guardrail_run 17.9 0.7 0.9 0 -0.3
    """,
    "aviation": """
        aircraft_steel_hangar 44.3 30.2 11.9 3.7 0.7
        airport_control_tower 25.7 15.8 36.9 4.5 -0.1
        passenger_jetway_boarding_bridge 28.4 10.7 7.7 0 0.7
        portable_helipad_mat_zone 16.6 16.6 0.3
        runway_approach_light_bar 12 0.7 3.1
        wildfire_retardant_bladder_pad 11.5 8.9 1.3
        windsock_mast_assembly 12.3 12.8 6.3 -0.1 0.2
    """,
    "aircraft": """
        attack_helicopter 13 15.9 5 0 -0.4
        business_jet_aircraft 20 21.9 6.6
        fighter_jet_aircraft 11.3 15.9 4.6 0 0.3
        heavy_cargo_freighter_jet 51 52 16.9
        heavy_lift_firefighting_heli 16.4 18.8 7.8 0 -0.4
        male_recon_uav_drone 16.8 11.5 3.5 0.2 -0.2
        military_transport_turboprop 40.8 30 12
        narrowbody_airliner_jet 35 37.6 11.8
        regional_turboprop_aircraft 27 27 7.7
        single_engine_cessna_plane 9.7 8.9 2.7 0 -0.9
        twin_engine_prop_aircraft 10 8.9 3 0.2 -1.2
        utility_helicopter 12.3 14.6 4.9 0 -1.2
        widebody_airliner_jet 60.9 63 17.2
    """,
    "vehicle": """
        aircraft_pushback_tug 7 2.6 2.1 -0.7 0
        ambulance_box_truck 7 2.8 2.8
        aviation_fuel_bowser_truck 11.1 3 3.2
        baggage_belt_loader_cart 9.8 4.8 3.1 0.2 0.3
        boat_on_road_trailer 7.5 2.7 2.2
        box_delivery_truck 9.9 3.6 3.6
        burned_vehicle_shell_wreck 4.4 2.4 1.5
        camper_rv_motorhome 10.1 2.8 3.5 -0.4 -0.1
        city_transit_bus 12.6 3.1 3.2
        compact_hatchback_car 4.1 2.2 1.5
        fire_engine_pumper 9.9 3.2 3.2
        flatbed_equipment_trailer 7.5 2.6 2.1 0.4 0
        flatbed_freight_truck 19.4 3.2 3.7
        fuel_tanker_semi_truck 19.1 3.2 3.7
        garbage_refuse_truck 9.9 3.3 3.5
        luxury_sedan_car 5.1 2.3 1.5
        police_patrol_cruiser 5.1 2.4 2.3
        semi_tractor_trailer_53ft 21.2 3.2 4.1
        suburban_vehicle 6.3 2.6 1.9
        utility_atv_quad 2.3 1.3 1.3
        utility_bucket_truck 9.3 3.9 3.5 -0.2 0.2
        yellow_school_bus 11.1 3.1 3.2
    """,
    "machine": """
        articulated_haul_truck 10.8 3.8 4 -0.1 0.2
        articulated_wheel_loader 8.1 3.6 3.9 0.2 0.4
        combine_harvester 9.6 6.6 3.8
        concrete_mixer_drum_truck 9.4 2.9 3.8 -0.3 0
        container_reach_stacker 12.9 12.7 8 1.2 0
        dump_truck_tandem 8.3 3.2 3.7
        feller_buncher_forestry 7.6 3.2 3.6
        grain_auger_wagon 6.7 3.5 3.5 0.3 0
        hydraulic_crawler_excavator 10.2 3.5 3.6 1.9 0
        industrial_warehouse_forklift 2.6 1.3 2.4
        log_skidder_machine 9.4 3.3 3.2 -1.2 0.2
        mobile_all_terrain_crane 18.2 8.4 17.6 -1.9 0.5
        motor_road_grader 8.7 2.8 3.7 -0.3 0
        rail_maintenance_tamper 16.4 3.6 4.7
        round_hay_baler 6.6 3.8 2.8 -0.7 0.6
        row_crop_farm_tractor 5.6 2.8 3.2 0.2 0
        scissor_aerial_lift 2.8 1.5 4.9
        self_propelled_crop_sprayer 8.4 18.2 3.8 -0.6 0
        skid_steer_loader 3.4 1.8 2
        telescopic_forklift_telehandler 5.3 2.8 2.6
        tracked_bulldozer 6.2 3.9 3.8
        ultra_class_mining_haul_truck 14.7 9.3 7.5 0.1 0.3
        vibratory_asphalt_roller 5.4 2.3 3
    """,
    "military": """
        amphibious_hovercraft_lcac 27 14.2 7.9 0.2 0
        main_battle_tank 9.9 4 3 0.9 0
        military_cargo_6x6_truck 7.8 3.2 3.1
        mobile_radar_command_truck 11 4.7 7.8
        tactical_utility_4x4 5.3 2.9 2.3
        wheeled_apc_carrier 7.3 3.2 2.7
    """,
    "rail": """
        ballasted_rail_track_section 7.4 16.6 0.8
        commuter_rail_coach 27 3.6 5.7
        covered_grain_hopper_car 20.1 3.5 5.4
        diesel_electric_locomotive 25.5 3.6 5.3
        double_stack_intermodal_wellcar 23.7 3.5 6.8
        high_speed_passenger_train_car 27 3.6 6.4
        light_rail_tram_car 22.1 3 5.6
        open_coal_gondola_car 18.8 3.5 4.9
        rail_boxcar_50ft 19.2 3.5 5.3
        rail_catenary_portal_mast 14.2 14.4 8.2 -0.2 0.2
        rail_signal_gantry_bridge 18.2 14.6 9.7 1.3 0.1
        rail_tank_car_dot111 20.2 3.5 5.8
        rail_turnout_switch_section 8.9 18.7 2.7 0.3 0
        railroad_grade_crossing_gate 17.3 18.7 4.7 -0.8 0.2
    """,
    "marine": """
        aquaculture_fish_cage_ring 21.1 20.9 2.1
        bulk_carrier_cargo_ship 120 20 31.4
        canal_lock_miter_gate 17.7 27.3 6.1 0 -1.2
        center_console_motorboat 8.6 2.7 5.1
        channel_navigation_buoy 2.4 2.4 4.5
        coast_guard_patrol_cutter 35.8 7.3 14.3
        coastal_breakwater_tetrapods 17.7 10.5 3.8
        coastal_seawall_revetment 60 14 9
        commercial_fishing_trawler 24.5 8.1 9.5 -0.3 0
        concrete_quay_bollard_fender 19.1 14.4 3.7 -0.1 -1.7
        cruising_sailboat_moored 15.4 4.4 17.9 1.1 0
        floating_marina_dock_slip 16.3 20 3.9 0 -4.4
        harbor_tugboat 29 11.3 16.2
        naval_frigate_warship 120 15 28.4
        offshore_jackup_platform 55 57 32.5 6.8 15.9
        oil_product_tanker_ship 115 19 30
        panamax_container_ship 140 22 36
        river_push_tug_barge 55 9.9 11.5
        roro_vehicle_ferry 77.8 18 21.3
        timber_pilings_pier_section 21.7 6.8 4.1
    """,
    "crossing": """
        concrete_box_girder_span 32 12 17.7
        concrete_culvert 64 65.6 6.9 0 -0.7
        concrete_spillway_chute 36.9 37.1 7.8 0 -2.9
        concrete_spillway_gate_bay 60 50 21.2 0 8
        concrete_tunnel_portal 76.8 69.5 25 0.2 -10
        corrugated_steel_arch_culvert 54 35.5 3.2
        covered_wooden_bridge 6.5 38 7.4
        irrigation_canal_headgate 1.9 7.4 2.8 0.4 0
        park_wooden_footbridge 9.3 3 1.8
        pedestrian_footbridge_truss 32 4 14
        steel_truss_highway_bridge 32 9.5 17.4
        suspension_bridge_tower_bay 60 21 38.2
        timber_trestle_bridge_bent 6 33 19.4
    """,
    "street": """
        aerial_photogrammetry_gcp_target 2.1 1.4 2.1 1.1 -0.9
        bike_share_dock_station 8.6 2.7 3.5 0 0.2
        cantilever_traffic_signal_mast 12.3 2.6 8.5 2.9 -0.7
        concrete_planter_bench_bay 5.4 1.7 1.3 0.1 -0.2
        outdoor_cafe_patio_set 6.9 4.2 2.6
        overhead_highway_sign_gantry 16 13 7.5
        radiometric_tarp_calibration_pad 12 9 1.3
        roadside_billboard_monopole 14 11.1 15.9
        roadwork_barricade_cone_zone 11.8 3.9 2.7
        street_market_canopy_stall 10.3 4.6 3.2 0 0.2
        trailhead_kiosk_signboard 4.6 1.9 2.8
    """,
    "tree": """
        acacia_umbrella_tree 15.9 16.6 8.9
        almond_orchard_tree 7.3 6.1 6.1
        alpine_krummholz_pine 6.8 5 2.7
        american_beech 22.5 24 20.2
        american_elm 17.9 17.9 20.1
        apple_orchard_tree 7.9 7.2 5.6
        bald_cypress 21.2 27.3 27.1
        balsam_fir 15.7 15.3 16.9
        black_cherry 13.4 13.5 19.6
        black_spruce 11.5 10.8 13
        blue_spruce 12.8 13.1 14.8
        california_fan_palm 8.9 9.4 16.9
        citrus_grove_tree 7.7 7.7 4.8
        coast_redwood 14.9 12.6 34.4
        coconut_palm 14.9 14.9 19.1
        date_palm 8.3 8 16.6
        douglas_fir 16.3 16.1 34.5
        eastern_cottonwood 24.8 23.9 28.1
        eastern_hemlock 15.5 15.6 23.7
        eastern_white_pine 25.9 25.8 30.3
        eucalyptus_gum 17.1 18.6 23.3
        giant_sequoia 41.3 40.3 50.3
        ginkgo_biloba 10.5 10.1 20
        honeylocust 20.8 17.4 17.1
        incense_cedar 16.7 18.3 27.1
        italian_cypress 10.5 11 14.4
        japanese_maple 7 6.9 4.9
        joshua_tree 5.3 5.9 6.1
        live_oak 16.4 15.8 12.2
        loblolly_pine 32.2 32.8 28.6
        lodgepole_pine 10.2 10.4 18.8
        london_plane_tree 19.9 18.3 23.7
        mangrove_cluster 12.8 12.8 7.7
        mesquite_tree 11.1 10.4 6.5
        northern_red_oak 23.7 23.9 23.4
        olive_tree 7.8 9 6.4
        paper_birch 11.9 11.7 16.7
        pecan_tree 23.7 23.5 23.7
        pinyon_pine 12.4 12.3 6.9
        ponderosa_pine 10.1 9.6 19.4
        quaking_aspen 7.5 7.4 14.5
        red_alder 9.2 9.8 17.9
        red_maple 16.4 17.5 19.6
        royal_palm 10.4 11 21.2
        saguaro_cactus 5 5.1 8
        southern_magnolia 13.9 13.5 16.4
        sugar_maple 18.1 19.2 21.6
        sugar_pine 19.5 18.2 37.7
        sweetgum 14.3 15.8 21.4
        tamarisk_saltcedar 5.7 5.9 5.3
        tuliptree 16.1 16.9 31
        weeping_willow 16.7 15.2 15.5
        western_juniper 10.3 10.3 8.4
        western_redcedar 17.1 16.5 32.1
        white_fir 16.6 16.3 26.7
        white_oak 29.9 31.9 20.7
        wildfire_burned_snag 7.1 7.1 19.6
    """,
    "shrub": """
        bamboo_grove 6.3 6.7 8.4
        big_sagebrush 2.8 2.9 1.6
        blackberry_bramble 4.4 3.5 2.1
        cattail_reed_bed 5.6 5.7 2.7
        coastal_sea_oats_dune 4.9 4 2.5
        creosote_bush 4.1 4.2 2.2
        fern_cluster 2.4 2.4 0.8
        greenleaf_manzanita 3.5 3.6 1.5
        mountain_mahogany_shrub 4.7 4.8 3.3
        prickly_pear_cluster 3.6 3.6 1.2
        sandbar_willow_thicket 7.8 6.4 3.9
    """,
    "deadwood": """
        fallen_nurse_log 10.8 1.6 1
        slash_brush_pile 4.1 4.1 1.7
        tidal_mudflat_driftwood_bank 9 5 1.5
        weathered_tree_stump 1.9 1.8 1
    """,
    "geology": """
        alluvial_dry_wash_gully 19 12 0.4
        alpine_ice_serac_block 7.4 5.5 6.8 0.2 0.1
        avalanche_debris_cone 17.1 12.4 3.7 -0.2 0.4
        coastal_sea_stack_arch 13.9 7.8 11 -0.3 -0.1
        columnar_basalt_cliff_face 20.1 14.1 9.6 -0.2 -0.1
        desert_barchan_sand_dune 30 26 5.5 2.2 2.1
        frozen_pond_ice_hummock 13 13 0.4 0.2 0
        glacial_erratic_boulder 7.5 6 4.3
        granite_outcrop 11 8.5 4.2
        karst_limestone_outcrop 12 9 4.8
        permafrost_patterned_mound 11.7 11.2 0.4 0.2 0
        red_sandstone_hoodoo_butte 13 13 11.5
        river_cobble_gravel_bar 16 9 1
        talus_scree_boulder_fan 18.4 15.3 4.6 1.5 1.2
        wind_sculpted_snow_drift 11.2 6.4 2.3 -0.1 -0.3
    """,
    "earthwork": """
        construction_excavation_trench 15.5 19.4 2.1 -0.6 -1.1
        downed_powerline_pole_wreck 10 3.8 1.4 0.3 -0.2
        impact_blast_crater 15.2 19.4 2.2 -2.4 -0.3
        landslide_headscarp_slump 21.1 22.2 4.9 -2.5 -1.3
        quarry_benched_rock_wall 24.4 17.9 10.3 0.3 -1.4
        sinkhole_collapse_pit 14.2 16.4 2.2 -2.6 -1.5
    """,
}

# Clearance to any other footprint, and the steepest mean slope the category is placed on.
_SITING = {
    "shelter": (0.6, 24), "dwelling": (2.0, 20), "outbuilding": (1.5, 14), "civic": (4.0, 8), "industrial": (4.0, 6),
    "farm": (1.5, 10), "utility": (1.2, 10), "comms": (1.5, 14), "sanitation": (0.7, 14), "lighting": (0.3, 20),
    "storage": (0.6, 14), "security": (0.05, 14), "fence": (0.05, 25), "aviation": (2.0, 6), "aircraft": (3.0, 4),
    "vehicle": (0.6, 12), "machine": (1.0, 14), "military": (0.8, 14), "rail": (1.0, 3), "marine": (2.0, 3),
    "crossing": (0.5, 20), "street": (0.6, 10), "tree": (0.0, 42), "shrub": (0.0, 40), "deadwood": (0.3, 32),
    "geology": (0.5, 32), "earthwork": (1.0, 25), "goods": (0.05, 25), "person": (0.2, 25), "animal": (0.3, 25),
}  # fmt: skip
CATEGORIES = tuple(_SITING)
_SLOPED = {"vehicle", "machine", "military", "deadwood", "geology", "earthwork"}
_LOOSE = {"tree", "shrub", "goods", "person", "animal", *_SLOPED}

# Plugins built on sierra::structgen, which share its parameter names.
_STRUCTGEN = {
    "corrugated_tin_shack", "refugee_relief_tent_cluster", "quonset_hut", "construction_site_trailer", "manufactured_mobile_home",
    "yurt_camp_dwelling", "a_frame_cabin", "log_cabin", "alpine_timber_chalet", "adobe_pueblo_house", "cape_cod_cottage",
    "colonial_two_story_house", "japanese_machiya_house", "mediterranean_stone_house", "modern_flat_roof_home", "ranch_house",
    "spanish_stucco_villa", "suburban_craftsman", "suburban_duplex_house", "victorian_gable_house", "weathered_brick_house",
    "brick_townhouse_row", "courtyard_apartment_complex", "three_story_apartment_block", "midrise_residential_tower",
    "backyard_garden_shed", "detached_two_car_garage",
}  # fmt: skip

# Parameters that set the footprint, with the values it was measured at: along X, then along Y.
_SPANS = {
    "corrugated_tin_shack": (("width", 4.5), ("depth", 3.8)),
    "refugee_relief_tent_cluster": (("width", 4.0), ("depth", 6.0)),
    "construction_site_trailer": (("width", 12.0), ("depth", 3.2)),
    "quonset_hut": (("width", 7.5), ("depth", 12.0)),
    "yurt_camp_dwelling": (("width", 6.5), ("width", 6.5)),
    "stacked_cordwood_pile": (("length", 3.5), ("depth", 1.2)),
    "hesco_bastion_barrier_wall": (("length", 14.0), None),
    "chain_link_razor_fence_section": (("length", 16.0), None),
    "portable_site_toilet_bank": (("units", 4.0, 1.225), None),
    "picnic_table_shelter_pavilion": (("length", 8.0), ("width", 5.5)),
    "street_market_canopy_stall": (("stalls", 3.0, 3.12), None),
    "fallen_nurse_log": (("length", 10.0), None),
}
# Tents side by side and in depth for each cluster `count`.
_TENT_GRID = {1: (1, 1), 2: (2, 1), 3: (2, 2), 4: (2, 2), 5: (2, 3), 6: (2, 3)}

_PARAMS = {
    **{name: {"parking_pad": 0} for name in (
        "compact_hatchback_car", "luxury_sedan_car", "suburban_vehicle", "police_patrol_cruiser", "box_delivery_truck",
        "ambulance_box_truck", "fire_engine_pumper", "camper_rv_motorhome",
    )},
    **{name: {"apron": 0} for name in ("utility_helicopter", "heavy_lift_firefighting_heli")},
    "chain_link_razor_fence_section": {"return": 0},
}  # fmt: skip

# Assets that draw their own ground: width, depth and centre of the patch. The compiler strips it unless a prop keeps it.
_GROUND = {
    "campsite_tent_firepit_pad": (28, 28, 0, 0),
    "picnic_table_shelter_pavilion": (28, 28, 0, 0),
    "trailhead_kiosk_signboard": (26, 26, 0, 0),
    "stock_watering_trough_tank": (22, 16, 0, 0),
    "granite_outcrop": (30, 24, 0, 0),
    "glacial_erratic_boulder": (21.5, 21.5, 0, 0),
    "karst_limestone_outcrop": (26, 22, 0, 0),
    "red_sandstone_hoodoo_butte": (27, 27, 0, 0),
    "talus_scree_boulder_fan": (32, 26.5, 0, 0),
    "alluvial_dry_wash_gully": (84, 56, 0, 0.5),
    "river_cobble_gravel_bar": (40, 30, 0, 0),
    "permafrost_patterned_mound": (14, 14, 0, 0),
    "frozen_pond_ice_hummock": (14, 14, 0, 0),
    "fallen_nurse_log": (12, 5.2, 0, 0),
    "weathered_tree_stump": (5.4, 5.4, 0, 0),
    "slash_brush_pile": (7.4, 7.4, 0, 0),
    "wildfire_burned_snag": (7, 7, 0, 0),
    "chain_link_razor_fence_section": (34, 26, 0, -1),
    "hesco_bastion_barrier_wall": (36, 28, 0, 0),
    "concrete_t_wall_blast_barrier": (38, 28, 0, 0),
    "military_checkpoint_gatehouse": (36, 38, 1, 2),
}
# How deep rock and dead wood are bedded in the soil.
_SINK = {"wildfire_burned_snag": -0.22, "fallen_nurse_log": -0.2, "weathered_tree_stump": -0.14, "slash_brush_pile": -0.16, "granite_outcrop": -0.4, "glacial_erratic_boulder": -0.3, "karst_limestone_outcrop": -0.4, "red_sandstone_hoodoo_butte": -0.5,
         "talus_scree_boulder_fan": -0.12}  # fmt: skip
# Water, verges or tussocks around these reach far past the object, up to kilometres for ships. A pad cut to
# their full bounds would flatten the tile, so it is sized from the footprint instead.
_SPREADING = {
    "aeration_treatment_basin", "agricultural_windpump_mill", "anaerobic_digester_dome", "aquaculture_fish_cage_ring",
    "attack_helicopter", "automated_weather_station_asos", "backyard_wooden_deck_pergola", "bulk_carrier_cargo_ship",
    "canal_lock_miter_gate", "cellular_monopole_tower", "cemetery_mausoleum_plot", "center_console_motorboat",
    "center_pivot_irrigation_span", "channel_navigation_buoy", "circular_clarifier_basin", "coal_ash_conveyor_gallery",
    "coast_guard_patrol_cutter", "coastal_breakwater_tetrapods", "coastal_seawall_revetment", "cobra_head_streetlight_pole",
    "commercial_fishing_trawler", "concrete_bandstand_pavilion", "concrete_box_girder_span", "concrete_quay_bollard_fender",
    "concrete_spillway_gate_bay", "concrete_stave_silo", "covered_wooden_bridge", "cruising_sailboat_moored", "fighter_jet_aircraft",
    "fire_hydrant_curb_assembly", "floating_marina_dock_slip", "flood_sandbag_levee_wall", "gabion_wire_retaining_wall",
    "ground_mount_solar_tracker", "guyed_broadcast_mast", "harbor_tugboat", "hardened_aircraft_shelter",
    "high_mast_interchange_light", "highway_sound_barrier_wall", "industrial_smokestack_chimney", "inground_swimming_pool",
    "irrigation_canal_headgate", "jersey_concrete_barrier_row", "lattice_deadend_tower", "military_transport_turboprop",
    "municipal_elevated_water_tower", "naval_frigate_warship", "offshore_jackup_platform", "oil_product_tanker_ship",
    "pad_mounted_transformer_box", "panamax_container_ship", "park_wooden_footbridge", "passenger_jetway_boarding_bridge",
    "pedestrian_footbridge_truss", "poly_rainwater_cistern", "privacy_wood_fence_section", "residential_greenhouse",
    "river_push_tug_barge", "roro_vehicle_ferry", "runway_approach_light_bar", "seismic_monitoring_vault",
    "self_supporting_lattice_telecom", "soccer_goal_pitch_corner", "solar_flashing_crosswalk_beacon", "stealth_monopine_cell_tower",
    "steel_monopole_transmission", "steel_truss_highway_bridge", "stone_retaining_wall_segment", "storm_drain_curb_inlet",
    "stormwater_detention_outfall", "stream_gauge_stilling_well", "substation_breaker_bay", "substation_power_transformer",
    "suspension_bridge_tower_bay", "timber_pilings_pier_section", "timber_trestle_bridge_bent", "transmission_pylon",
    "utility_pole_assembly", "w_beam_steel_guardrail_run", "windsock_mast_assembly",
}  # fmt: skip
# Depth of hollows below grade that the DEM would otherwise cover.
_RECESS = {"permafrost_patterned_mound": 0.45, "frozen_pond_ice_hummock": 0.9, "alluvial_dry_wash_gully": 2.7}


@dataclass(frozen=True)
class Niche:
    """Where a plant grows. Optima run from 0 to 1 across the site, tolerance is their common spread.

    ``moisture`` follows terrain wetness, ``elevation`` the height within the tile and ``sun`` the
    exposure, 0 on steep poleward slopes and 1 on steep equatorward ones.
    """

    stratum: str  # canopy, subcanopy, shrub or emergent
    moisture: float
    elevation: float
    sun: float
    tolerance: float = 0.3
    species_id: str | None = None  # entry in species_index.json for native vegetation


_NICHES = {
    # Conifers
    "ponderosa_pine": Niche("canopy", 0.25, 0.45, 0.75, 0.30, "pinus_ponderosa"),
    "douglas_fir": Niche("canopy", 0.50, 0.45, 0.35, 0.30, "pseudotsuga_menziesii"),
    "white_fir": Niche("canopy", 0.50, 0.60, 0.30, 0.28, "abies_concolor"),
    "lodgepole_pine": Niche("canopy", 0.38, 0.85, 0.50, 0.25, "pinus_contorta"),
    "sugar_pine": Niche("canopy", 0.38, 0.50, 0.50, 0.22, "pinus_lambertiana"),
    "incense_cedar": Niche("canopy", 0.35, 0.35, 0.60, 0.26, "calocedrus_decurrens"),
    "western_redcedar": Niche("canopy", 0.85, 0.15, 0.30, 0.22, "thuja_plicata"),
    "alpine_krummholz_pine": Niche("subcanopy", 0.20, 1.00, 0.55, 0.16),
    "coast_redwood": Niche("canopy", 0.75, 0.20, 0.35, 0.25, "sequoia_sempervirens"),
    "giant_sequoia": Niche("canopy", 0.65, 0.50, 0.45, 0.20),
    "blue_spruce": Niche("canopy", 0.65, 0.60, 0.40, 0.28, "picea_pungens"),
    "black_spruce": Niche("canopy", 0.65, 0.40, 0.40, 0.38, "picea_mariana"),
    "balsam_fir": Niche("canopy", 0.50, 0.55, 0.35, 0.30, "abies_balsamea"),
    "eastern_hemlock": Niche("canopy", 0.68, 0.35, 0.20, 0.24, "tsuga_canadensis"),
    "eastern_white_pine": Niche("canopy", 0.40, 0.60, 0.55, 0.30, "pinus_strobus"),
    "loblolly_pine": Niche("canopy", 0.45, 0.40, 0.60, 0.35, "pinus_taeda"),
    "pinyon_pine": Niche("canopy", 0.20, 0.65, 0.65, 0.28, "pinus_edulis"),
    "western_juniper": Niche("canopy", 0.20, 0.65, 0.55, 0.30, "juniperus_occidentalis"),
    "italian_cypress": Niche("canopy", 0.30, 0.50, 0.65, 0.35),
    "bald_cypress": Niche("canopy", 0.95, 0.05, 0.50, 0.18),
    # Broadleaf trees
    "white_oak": Niche("canopy", 0.32, 0.60, 0.65, 0.30, "quercus_alba"),
    "northern_red_oak": Niche("canopy", 0.38, 0.65, 0.50, 0.30, "quercus_rubra"),
    "sugar_maple": Niche("canopy", 0.50, 0.50, 0.40, 0.28, "acer_saccharum"),
    "red_maple": Niche("canopy", 0.62, 0.40, 0.50, 0.38, "acer_rubrum"),
    "american_beech": Niche("canopy", 0.50, 0.50, 0.35, 0.26, "fagus_grandifolia"),
    "american_elm": Niche("canopy", 0.70, 0.20, 0.50, 0.28, "ulmus_americana"),
    "black_cherry": Niche("canopy", 0.42, 0.50, 0.55, 0.32, "prunus_serotina"),
    "tuliptree": Niche("canopy", 0.60, 0.30, 0.45, 0.25, "liriodendron_tulipifera"),
    "sweetgum": Niche("canopy", 0.62, 0.25, 0.55, 0.28, "liquidambar_styraciflua"),
    "paper_birch": Niche("canopy", 0.50, 0.60, 0.40, 0.32, "betula_papyrifera"),
    "quaking_aspen": Niche("canopy", 0.70, 0.45, 0.45, 0.24, "populus_tremuloides"),
    "red_alder": Niche("canopy", 0.85, 0.15, 0.45, 0.22, "alnus_rubra"),
    "eastern_cottonwood": Niche("canopy", 0.92, 0.08, 0.55, 0.16, "populus_deltoides"),
    "weeping_willow": Niche("canopy", 0.97, 0.05, 0.55, 0.13),
    "honeylocust": Niche("canopy", 0.40, 0.35, 0.60, 0.32, "gleditsia_triacanthos"),
    "pecan_tree": Niche("canopy", 0.60, 0.25, 0.55, 0.28),
    "southern_magnolia": Niche("canopy", 0.65, 0.30, 0.50, 0.28),
    "live_oak": Niche("canopy", 0.45, 0.40, 0.45, 0.32, "quercus_agrifolia"),
    "olive_tree": Niche("subcanopy", 0.28, 0.50, 0.70, 0.30),
    "eucalyptus_gum": Niche("canopy", 0.55, 0.30, 0.50, 0.32),
    "acacia_umbrella_tree": Niche("canopy", 0.25, 0.40, 0.65, 0.32),
    "mesquite_tree": Niche("canopy", 0.60, 0.25, 0.55, 0.28),
    "tamarisk_saltcedar": Niche("subcanopy", 0.92, 0.08, 0.50, 0.18),
    "mangrove_cluster": Niche("canopy", 1.00, 0.02, 0.50, 0.12),
    "joshua_tree": Niche("canopy", 0.22, 0.65, 0.55, 0.30),
    "saguaro_cactus": Niche("emergent", 0.15, 0.55, 0.80, 0.28),
    "wildfire_burned_snag": Niche("canopy", 0.35, 0.60, 0.60, 0.45),
    # Shrubs and forest floor
    "greenleaf_manzanita": Niche("shrub", 0.20, 0.60, 0.80, 0.26, "arctostaphylos_patula"),
    "mountain_mahogany_shrub": Niche("shrub", 0.20, 0.70, 0.75, 0.26, "cercocarpus_montanus"),
    "big_sagebrush": Niche("shrub", 0.20, 0.50, 0.65, 0.35, "artemisia_tridentata"),
    "creosote_bush": Niche("shrub", 0.15, 0.35, 0.65, 0.32, "larrea_tridentata"),
    "prickly_pear_cluster": Niche("shrub", 0.15, 0.55, 0.80, 0.28),
    "blackberry_bramble": Niche("shrub", 0.60, 0.35, 0.60, 0.30),
    "fern_cluster": Niche("shrub", 0.75, 0.35, 0.25, 0.26),
    "sandbar_willow_thicket": Niche("shrub", 0.98, 0.05, 0.55, 0.13, "salix_exigua"),
    "cattail_reed_bed": Niche("shrub", 1.00, 0.02, 0.50, 0.09),
    "coastal_sea_oats_dune": Niche("shrub", 0.30, 0.10, 0.60, 0.25),
}


@dataclass(frozen=True)
class Asset:
    name: str
    category: str
    footprint: tuple[float, float, float, float]  # width, depth and centre offset
    height: float
    clearance: float
    max_slope_deg: float
    align: bool  # follow the slope instead of standing plumb
    supports_structgen: bool = False
    params: dict = field(default_factory=dict)
    ground: tuple[float, float, float, float] | None = None
    recess: float = 0.0
    lift: float = 0.0
    niche: Niche | None = None

    @property
    def spreads(self) -> bool:
        """Whether the model's bounds reach far past the footprint."""
        return self.ground is not None or self.name in _SPREADING

    @property
    def structure(self) -> bool:
        """Whether it needs a level pad."""
        return self.category not in _LOOSE

    @property
    def crown_radius(self) -> float:
        return (self.footprint[0] + self.footprint[1]) / 4

    def footprint_for(self, params: dict) -> tuple[float, float, float, float]:
        """The footprint after overriding the parameters that set its size."""
        w, d, cx, cy = self.footprint
        spans = _SPANS.get(self.name)
        if not spans:
            return self.footprint
        size = [w, d]
        for axis, span in enumerate(spans):
            if span and span[0] in params:
                size[axis] += (params[span[0]] - span[1]) * (span[2] if len(span) > 2 else 1)
        if self.name == "refugee_relief_tent_cluster":
            across, deep = _TENT_GRID[int(params.get("count", 4))]
            size = [size[0] * across, size[1] * deep]
        return round(size[0], 3), round(size[1], 3), cx, cy


def define(
    name: str, category: str, width: float, depth: float, height: float, cx: float = 0.0, cy: float = 0.0, **fields
) -> Asset:  # fmt: skip
    """An entry with the siting rules of its category. ``fields`` override any other field of ``Asset``."""
    if category not in _SITING:
        raise ValueError(f"Unknown category {category} for {name}; choose from {', '.join(_SITING)}")
    clearance, slope = _SITING[category]
    lift = 0.024 if category in ("vehicle", "machine", "military") else 0.0
    return Asset(**{
        "name": name, "category": category, "footprint": (width, depth, cx, cy), "height": height, "clearance": clearance,
        "max_slope_deg": slope, "align": category in _SLOPED, "lift": lift, **fields,
    })  # fmt: skip


def _build() -> dict[str, Asset]:
    found = {}
    for category, rows in _TABLE.items():
        for row in rows.strip().splitlines():
            name, *numbers = row.split()
            fields = {
                "supports_structgen": name in _STRUCTGEN, "recess": _RECESS.get(name, 0.0), "niche": _NICHES.get(name),
                "params": {**({"site_context": 0} if name in _STRUCTGEN else {}), **_PARAMS.get(name, {})},
            }  # fmt: skip
            if ground := _GROUND.get(name):
                fields |= {"ground": ground, "lift": 0.03 if name in _RECESS else _SINK.get(name, 0.0)}
                fields["align"] = category in _SLOPED or category == "security"
            elif name in _RECESS:
                fields["lift"] = 0.03
            found[name] = define(name, category, *map(float, numbers), **fields)
    return found


def _extend(catalog: dict[str, Asset]) -> dict[str, Asset]:
    """Add the assets that each of the modules beside this one describes."""
    from . import goods, life, lines, plants, structures  # they use ``define``

    for module in (goods, plants, structures, lines, life):
        for name, entry in module.ASSETS.items():
            if name in catalog or name != entry.name:
                raise ValueError(f"{module.__name__} describes {name} {'twice' if name in catalog else 'as ' + entry.name}")
            catalog[name] = entry
    return catalog


CATALOG = _extend(_build())


def asset(name: str) -> Asset:
    try:
        return CATALOG[name]
    except KeyError:
        raise ValueError(f"No asset {name} in the procgen catalog") from None


def by_category(*categories: str) -> list[Asset]:
    unknown = set(categories) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown category {min(unknown)}; choose from {', '.join(CATEGORIES)}")
    return [a for a in CATALOG.values() if a.category in categories]


def suitability(niche: Niche, moisture, elevation, sun):
    """Relative abundance of a plant, 1 at its optimum. Works on scalars and arrays."""
    d2 = (moisture - niche.moisture) ** 2 + 0.5 * (elevation - niche.elevation) ** 2 + 0.35 * (sun - niche.sun) ** 2
    return np.exp(-0.5 * d2 / niche.tolerance**2)
