"""Geometric solar position and registration against north-up LiDAR shadows."""

import math
from datetime import UTC, timedelta

import numpy as np
from scipy import ndimage as ndi


def _solar_terms(utc):
    """NOAA/Meeus declination (radians) and equation of time (minutes).

    https://gml.noaa.gov/grad/solcalc/calcdetails.html
    """
    # Julian centuries from J2000.0, 2000-01-01 12:00 UTC.
    t = (utc.timestamp() / 86400 - 10957.5) / 36525
    longitude = math.radians((280.46646 + t * (36000.76983 + 0.0003032 * t)) % 360)
    anomaly = math.radians(357.52911 + t * (35999.05029 - 0.0001537 * t))
    eccentricity = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    center = (
        math.sin(anomaly) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + math.sin(2 * anomaly) * (0.019993 - 0.000101 * t)
        + math.sin(3 * anomaly) * 0.000289
    )
    omega = math.radians(125.04 - 1934.136 * t)
    apparent = longitude + math.radians(center - 0.00569 - 0.00478 * math.sin(omega))
    seconds = 21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))
    tilt = math.radians(23 + (26 + seconds / 60) / 60 + 0.00256 * math.cos(omega))
    declination = math.asin(math.sin(tilt) * math.sin(apparent))
    y = math.tan(tilt / 2) ** 2
    equation = (
        y * math.sin(2 * longitude)
        - 2 * eccentricity * math.sin(anomaly)
        + 4 * eccentricity * y * math.sin(anomaly) * math.cos(2 * longitude)
        - 0.5 * y**2 * math.sin(4 * longitude)
        - 1.25 * eccentricity**2 * math.sin(2 * anomaly)
    )
    return declination, 4 * math.degrees(equation)


def solar_position(lat, lon, utc):
    """Return elevation and mathematical azimuth in degrees. Naive times are UTC."""
    utc = utc.astimezone(UTC) if utc.tzinfo else utc.replace(tzinfo=UTC)
    dec, equation = _solar_terms(utc)
    minutes = utc.hour * 60 + utc.minute + (utc.second + utc.microsecond / 1e6) / 60
    hour = math.radians((minutes + equation) / 4 + lon - 180)
    phi = math.radians(lat)
    # East/north components give 90 - compass azimuth, wrapped to [-180, 180].
    east = -math.cos(dec) * math.sin(hour)
    north = math.cos(phi) * math.sin(dec) - math.sin(phi) * math.cos(dec) * math.cos(hour)
    up = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(hour)
    return math.degrees(math.atan2(up, math.hypot(east, north))), math.degrees(math.atan2(north, east))


def slope_light(dx, dy, sun):
    """Irradiance relative to horizontal for a height gradient in east and north."""
    el = math.radians(sun["sun_elevation_deg"])
    az = math.radians(sun["sun_azimuth_deg"])
    sx, sy = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az)
    sz = max(0.15, math.sin(el))
    incidence = (sz - dx * sx - dy * sy) / np.sqrt(1 + dx**2 + dy**2)
    # A diffuse sky term keeps the inverse bounded on slopes facing away.
    return np.clip((incidence + 0.18) / (sz + 0.18), 0.68, 1.35)


def cast_shadows(hag, elevation, azimuth, spacing=1.0):
    """Sweep vertical HAG columns away from the sun, one major-axis cell per step."""
    shadow = np.zeros(hag.shape, bool)
    if elevation <= 0 or elevation >= 90:
        return shadow
    angle = math.radians(azimuth)
    dy, dx = math.sin(angle), -math.cos(angle)
    step = 1 / max(abs(dy), abs(dx))
    rise = spacing * step * math.tan(math.radians(elevation))
    rows, cols = hag.shape
    peak = np.fmax.reduce(hag, axis=None, initial=0)
    for i in range(1, min(max(rows, cols), int(peak / rise) + 1)):
        r, c = round(i * dy * step), round(i * dx * step)
        if abs(r) >= rows or abs(c) >= cols:
            break
        source = hag[max(-r, 0) : rows - max(r, 0), max(-c, 0) : cols - max(c, 0)]
        shadow[max(r, 0) : rows + min(r, 0), max(c, 0) : cols + min(c, 0)] |= source >= i * rise
    return shadow


def canopy_ceiling(hag, ground, sunlit, elevation, azimuth, spacing):
    """Bound older treetops by where a shadow could fall in the current survey."""
    angle = math.radians(azimuth)
    dy, dx = math.sin(angle), -math.cos(angle)
    step = 1 / max(abs(dy), abs(dx))
    rise = spacing * math.tan(math.radians(elevation))
    rows, cols = hag.shape
    result = hag.copy()
    y, x = np.nonzero((hag >= 2.2) & np.isfinite(ground + hag))
    z = ground[y, x] + hag[y, x]
    distance = hag[y, x] / rise
    # A single highlight or small gap between branches is inconclusive.
    clear = sunlit & (ndi.uniform_filter(sunlit.astype("float32"), 3) > 0.5)

    def project():
        i, j = np.rint(y + dy * distance), np.rint(x + dx * distance)
        valid = (i >= 0) & (j >= 0) & (i < rows) & (j < cols)
        return i.clip(0, rows - 1).astype(int), j.clip(0, cols - 1).astype(int), valid

    # Intersect the ray from each top with the DEM, allowing for local slope.
    for _ in range(3):
        i, j, valid = project()
        distance = np.where(valid & np.isfinite(ground[i, j]), (z - ground[i, j]) / rise, distance)
    i, j, valid = project()
    valid &= np.abs(ground[i, j] + distance * rise - z) <= rise
    # Descend only through a contiguous run of observed, sunlit ground.
    # Light passing underneath a high crown places no limit on its top.
    while (cut := valid & clear[i, j] & (distance > step)).any():
        y, x, distance = y[cut], x[cut], distance[cut] - step
        i, j, valid = project()
        height = distance * rise + ground[i, j] - ground[y, x]
        valid &= np.isfinite(height)
        result[y, x] = np.fmin(result[y, x], np.maximum(0, height))
    return result


def recover_sun(lat, lon, acquired, hag, observed, spacing=1.0, valid=None):
    """Fit the daylight arc to binary dark-pixel evidence on measured open ground."""
    utc = acquired.astimezone(UTC) if acquired.tzinfo else acquired.replace(tzinfo=UTC)
    noon = utc.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(minutes=4 * lon)
    noon -= timedelta(minutes=_solar_terms(noon)[1])
    estimate = utc if solar_position(lat, lon, utc)[0] > 0 else noon
    ground = np.isfinite(hag) & (hag < 0.8)
    if valid is not None:
        ground &= valid
    dark = ground & observed
    total, count = int(ground.sum()), int(dark.sum())
    best, score = estimate, 0.0

    def evaluate(time):
        nonlocal best, score
        el, az = solar_position(lat, lon, time)
        if el < 10:
            return
        prediction = cast_shadows(hag, el, az, spacing) & ground
        predicted = int(prediction.sum())
        # Binary normalized cross-correlation penalizes long, indiscriminate shadows.
        norm = math.sqrt(count * (total - count) * predicted * (total - predicted))
        if norm:
            corr = (total * int((prediction & dark).sum()) - predicted * count) / norm
            if corr > score:
                best, score = time, corr

    if 8 <= count < total and np.any(hag > 1.2):
        evaluate(estimate)
        for minutes in range(-180, 211, 15):
            evaluate(noon + timedelta(minutes=minutes))
        coarse = best
        for minutes in range(-14, 15, 2):
            evaluate(coarse + timedelta(minutes=minutes))
    if score < 0.1:
        best = estimate
    el, az = solar_position(lat, lon, best)
    return {
        "sun_elevation_deg": round(el, 4),
        "sun_azimuth_deg": round(az, 4),
        "time_utc": best.isoformat(timespec="seconds"),
        "shadow_correlation": round(score, 4),
    }
