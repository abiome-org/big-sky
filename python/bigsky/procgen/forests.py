"""Stands of the named biomes, described for a scene's summary."""

from __future__ import annotations

from . import ecology
from .biomes import BIOMES, PRESETS
from .geometry import resolve_density
from .site import Site


def grow_forest(
    site: Site, kind: str, density: float | str = "medium", *, native: float = 0.2, buffer: float = 0.0, years: int | None = None
) -> dict:
    """Grow a stand of a biome around whatever the site already holds. See ``ecology.grow``.

    ``native`` is the share of trees written as ``vegetation`` entries, which the compiler grows from species_index.json.
    ``buffer`` widens the cleared strip around camps in metres.
    """
    if kind not in BIOMES:
        raise ValueError(f"Unknown biome {kind}; choose from {', '.join(BIOMES)}")
    preset = PRESETS[kind]
    return ecology.grow(site, preset.spec, preset.years if years is None else years, density=resolve_density(density), native=native, buffer=buffer).to_json()


__all__ = ["BIOMES", "grow_forest"]
