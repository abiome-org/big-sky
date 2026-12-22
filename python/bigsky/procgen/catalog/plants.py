"""Plants beyond the main table: juvenile forms, understory, crops and deadwood.

``ASSETS`` maps each plugin in ``assets_src`` to its entry, and the package merges it into ``CATALOG``. ``define``
takes the name, the category, the width along the asset's X axis, the depth and the height in metres, then the offset
of the footprint's centre from the origin. Clearance and slope limits come from the category unless given::

    from . import Asset, Niche, define

    ASSETS = {
        "red_alder_sapling": define("red_alder_sapling", "tree", 1.2, 1.2, 3.0, niche=Niche("subcanopy", 0.8, 0.2, 0.5)),
    }

A name must be new to the catalog and match its plugin.
"""

from . import Asset, Niche, define

# Young trees count as shrubs here, so that whatever counts trees or their crowns means grown ones.
# Sizes hold for the parameters given. The thicket stands along its Y axis and leans over water at +X, and the thrown
# tree lies from its root plate at the origin toward +X.
ASSETS: dict[str, Asset] = {
    entry.name: entry
    for entry in (
        define("conifer_sapling_juvenile", "shrub", 1.7, 1.7, 3.0, params={"height": 3.0}, niche=Niche("subcanopy", 0.50, 0.50, 0.40, 0.40)),
        define("broadleaf_sapling_juvenile", "shrub", 2.0, 2.0, 3.0, params={"height": 3.0}, niche=Niche("subcanopy", 0.55, 0.45, 0.45, 0.40)),
        define("sword_fern_cluster", "shrub", 2.4, 2.2, 0.9, align=True, niche=Niche("shrub", 0.72, 0.35, 0.28, 0.28)),
        define("woodland_understory_shrub", "shrub", 2.6, 2.6, 1.4, niche=Niche("shrub", 0.55, 0.45, 0.40, 0.36)),
        define("riparian_alder_thicket", "shrub", 3.8, 8.0, 5.3, 0.3, 0.0, niche=Niche("subcanopy", 0.97, 0.05, 0.50, 0.14)),
        define("riparian_sedge_rush_clump", "shrub", 2.6, 2.4, 1.2, align=True, niche=Niche("shrub", 1.00, 0.03, 0.55, 0.12)),
        define("windthrow_rootwad_log", "deadwood", 12.6, 3.4, 2.5, 5.6, 0.0, params={"length": 11.0, "diameter": 0.55}),
        define("forest_standing_snag", "deadwood", 3.6, 3.6, 14.0, align=False, max_slope_deg=42.0, params={"height": 13.0, "dbh": 0.62}),
    )
}
