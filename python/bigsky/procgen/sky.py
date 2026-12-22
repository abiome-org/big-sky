"""Skies that fit a climate: sun, haze and clouds for the ``atmosphere`` block of a tile.

``sky_for`` draws a time of day and a weather that the climate is known for, and then the numbers inside them. Equal
arguments give equal skies. The sun stands between 14 and 58 degrees, mostly low enough for relief to throw shadows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .contract import Aerosol, AtmosphereContract, Cirrus, Clouds, Cumulus
from .geometry import rng_for

Range = tuple[float, float]


@dataclass(frozen=True)
class Daytime:
    elevation: Range  # degrees above the horizon
    azimuth: Range  # degrees from +X (east) toward +Y (north), for a sun that passes through the south


@dataclass(frozen=True)
class Weather:
    haze: float = 1.0  # times the usual optical depth of the climate's aerosol
    cover: Range | None = None  # share of the sky under cumulus
    depth: Range = (0.6, 1.0)  # thickness of the cumulus, in units of the climate's own
    tau: Range = (28, 55)  # optical depth through a cumulus
    cirrus: Range | None = None  # optical depth
    cirrus_cover: Range = (0.35, 0.7)
    preset: str | None = None  # where the air differs in kind from the climate's
    aod: Range | None = None  # absolute, in place of ``haze``


@dataclass(frozen=True)
class SkyClimate:
    preset: str
    aod: Range  # aerosol optical depth at 550 nm on an ordinary day
    base: Range  # height of the cumulus base above the ground
    depth: Range
    scale: Range  # width of one cloud. Below some 400 m they read as popcorn from the ground
    weather: dict[str, float] = field(default_factory=dict)  # relative frequency


TIMES = {
    "golden_hour": Daytime((14, 19), (-168, -148)),
    "morning": Daytime((19, 32), (-42, -8)),
    "late_morning": Daytime((28, 42), (-75, -40)),  # 10:00 to 11:15, when mapping satellites and aircraft pass
    "midday": Daytime((44, 58), (-108, -66)),
    "afternoon": Daytime((22, 38), (-168, -125)),
}
# Raking light most of the time
_TIME_ODDS = {"golden_hour": 0.14, "morning": 0.32, "late_morning": 0.18, "midday": 0.08, "afternoon": 0.28}

WEATHER = {
    "clear": Weather(haze=0.85),
    "high_cirrus": Weather(cirrus=(0.06, 0.24)),
    "scattered_cumulus": Weather(cover=(0.10, 0.27), cirrus=(0.02, 0.08), cirrus_cover=(0.2, 0.45)),
    "partly_cloudy": Weather(cover=(0.30, 0.48), depth=(0.8, 1.2), cirrus=(0.04, 0.14)),
    "overcast": Weather(haze=1.3, cover=(0.86, 0.96), depth=(0.7, 1.0), tau=(16, 30)),
    "marine_haze": Weather(preset="marine", aod=(0.2, 0.32), cirrus=(0.04, 0.12)),
    "alpine_crisp": Weather(preset="alpine", aod=(0.02, 0.045), cover=(0.05, 0.18), tau=(32, 60), cirrus=(0.02, 0.07), cirrus_cover=(0.2, 0.5)),
    "arid_dust": Weather(preset="inversion", aod=(0.24, 0.42), cirrus=(0.04, 0.14)),
}

# Mountain air is thin and blue under high, broken cloud. Deserts lie under pale warm dust with few clouds, very high.
# At sea the bases hang low in a white, humid sky, and summer over farmland builds broad soft heaps.
CLIMATES = {
    "montane": SkyClimate("alpine", (0.03, 0.07), (1900, 3100), (700, 1500), (520, 980), {
        "alpine_crisp": 4, "scattered_cumulus": 2, "partly_cloudy": 1.5, "clear": 1.5, "high_cirrus": 1.5}),
    "temperate": SkyClimate("rural", (0.09, 0.17), (1000, 1900), (700, 1500), (560, 1150), {
        "scattered_cumulus": 3, "partly_cloudy": 2.5, "clear": 1.2, "high_cirrus": 2, "overcast": 0.8}),
    "mediterranean": SkyClimate("rural", (0.08, 0.15), (1400, 2300), (400, 850), (420, 800), {
        "clear": 3, "high_cirrus": 3, "scattered_cumulus": 2, "partly_cloudy": 0.6}),
    "boreal": SkyClimate("alpine", (0.04, 0.09), (700, 1500), (450, 1000), (600, 1200), {
        "scattered_cumulus": 2, "partly_cloudy": 3, "high_cirrus": 2.5, "clear": 1, "overcast": 1.4}),
    "arid": SkyClimate("rural", (0.12, 0.24), (2700, 3900), (450, 1000), (550, 1100), {
        "clear": 2.5, "high_cirrus": 3, "arid_dust": 3, "scattered_cumulus": 1}),
    "coastal": SkyClimate("marine", (0.11, 0.20), (450, 1000), (300, 650), (400, 900), {
        "scattered_cumulus": 2.5, "partly_cloudy": 2, "marine_haze": 3, "clear": 0.8, "high_cirrus": 1.2, "overcast": 0.8}),
    "river_valley": SkyClimate("rural", (0.13, 0.24), (800, 1500), (800, 1700), (600, 1200), {
        "scattered_cumulus": 3, "partly_cloudy": 3, "high_cirrus": 1.5, "clear": 0.8, "overcast": 0.6}),
    "tropical": SkyClimate("marine", (0.12, 0.24), (500, 950), (1000, 2300), (650, 1300), {
        "partly_cloudy": 4, "scattered_cumulus": 3, "high_cirrus": 1, "marine_haze": 0.6}),
    "urban": SkyClimate("inversion", (0.16, 0.30), (1100, 1900), (500, 1000), (500, 1000), {
        "scattered_cumulus": 2, "partly_cloudy": 2, "clear": 2, "high_cirrus": 2.5, "overcast": 0.6}),
}  # fmt: skip


def _choose(rng, odds: dict[str, float]) -> str:
    names = list(odds)
    weights = [odds[name] for name in names]
    return names[int(rng.choice(len(names), p=[w / sum(weights) for w in weights]))]


def _known(value: str, kind: str, names) -> str:
    if value not in names:
        raise ValueError(f"Unknown {kind} {value}; choose from {', '.join(names)}")
    return value


def sky_for(
    climate: str, seed: int, *, time_of_day: str | None = None, weather: str | None = None, clouds_in_orbital: bool = False
) -> AtmosphereContract:
    """The sky over a tile of ``climate``. ``time_of_day`` (``TIMES``) and ``weather`` (``WEATHER``) are drawn if not given."""
    air = CLIMATES[_known(climate, "climate", CLIMATES)]
    # Every part has draws of its own, so that fixing the weather leaves the sun where it was. The climate is part of
    # them, or all places of one seed would share a sun and a pattern of clouds.
    days, skies, sun, haze, clouds = (rng_for(seed, "sky", climate, part) for part in ("time", "weather", "sun", "haze", "clouds"))
    time = TIMES[_known(time_of_day or _choose(days, _TIME_ODDS), "time of day", TIMES)]
    kind = WEATHER[_known(weather or _choose(skies, air.weather), "weather", WEATHER)]

    aod = haze.uniform(*(kind.aod or air.aod)) * (1.0 if kind.aod else kind.haze)
    cumulus = cirrus = None
    share, base, depth, scale, tau, veil, veiled = clouds.random(7)

    def within(span: Range, at: float) -> float:
        return span[0] + (span[1] - span[0]) * float(at)

    if kind.cover:
        cumulus = Cumulus(
            round(within(kind.cover, share), 3), base_m=round(within(air.base, base)), depth_m=round(within(air.depth, depth) * within(kind.depth, share)),
            scale_m=round(within(air.scale, scale)), optical_depth=round(within(kind.tau, tau), 1),
        )  # fmt: skip
    if kind.cirrus:
        cirrus = Cirrus(round(within(kind.cirrus, veil), 3), coverage=round(within(kind.cirrus_cover, veiled), 3))
    return AtmosphereContract(
        kind.preset or air.preset,
        sun_elevation_deg=round(float(sun.uniform(*time.elevation)), 2),
        sun_azimuth_deg=round(float(sun.uniform(*time.azimuth)), 2),
        aerosol=Aerosol(round(float(aod), 4)),
        clouds=Clouds(cumulus, cirrus, seed=int(clouds.integers(2**32))) if cumulus or cirrus else None,
        clouds_in_orbital=clouds_in_orbital,
    )


def golden_hour(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, time_of_day="golden_hour", **options)


def morning(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, time_of_day="morning", **options)


def late_morning(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, time_of_day="late_morning", **options)


def midday(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, time_of_day="midday", **options)


def afternoon(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, time_of_day="afternoon", **options)


def clear(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, weather="clear", **options)


def scattered_cumulus(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, weather="scattered_cumulus", **options)


def partly_cloudy(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, weather="partly_cloudy", **options)


def overcast(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, weather="overcast", **options)


def marine_haze(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, weather="marine_haze", **options)


def alpine_crisp(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, weather="alpine_crisp", **options)


def arid_dust(climate: str, seed: int, **options) -> AtmosphereContract:
    return sky_for(climate, seed, weather="arid_dust", **options)
