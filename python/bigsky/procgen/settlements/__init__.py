"""Named place PRESETS with builders, site selection, ground and suggested tile size."""

from ..geometry import resolve_density
from ..site import Site
from . import (
    airfield,
    extraction,
    fob,
    harbour,
    humanitarian,
    industry,
    informal,
    outpost,
    rural,
    town,
)

PRESETS = {
    name: preset
    for module in (informal, humanitarian, fob, outpost, airfield, rural, town, harbour, industry, extraction)
    for name, preset in module.PRESETS.items()
}
CAMPS = {name: PRESETS[name]["builder"] for name in ("humanitarian_camp", "informal_settlement", "forward_ops_base", "dispersed_outpost")}


def build_camp(site: Site, kind: str, density: float | str = "medium", *, extent: float | None = None) -> dict:
    """Lay out a camp on a site. An explicit extent gives its half width in metres."""
    if kind not in CAMPS:
        raise ValueError(f"Unknown camp type {kind}; choose from {', '.join(CAMPS)}")
    if extent is not None and not 25 <= extent <= 0.5 * min(site.terrain.size):
        raise ValueError("Camp extent must be at least 25 m and fit inside the tile")
    summary = CAMPS[kind](site, resolve_density(density), extent=extent)
    summary.setdefault("extent_m", extent or (0.42 if kind == "humanitarian_camp" else 0.4) * min(site.terrain.size))
    return summary
