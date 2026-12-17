"""Robust piecewise-planar roof fits in the footprint's oriented frame."""

import math

import numpy as np
from scipy import ndimage as ndi

from .solar import slope_light


def roof_light(fit, polygon, x, y, sun):
    """Select the incident illumination of the same facets built by Roof."""
    kind = fit["roof_type"]
    rise = fit["ridge_height_m"] - fit["eave_height_m"]
    if kind == "flat" or rise <= 0 or not fit["samples"]:
        return np.ones_like(x)
    angle = math.radians(fit["roof_azimuth_deg"])
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array([[c, s], [-s, c]])
    uv = np.asarray(polygon.exterior.coords)[:, :2] @ axes.T
    u, v = c * x + s * y, -s * x + c * y
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    dv = rise / (hi[1] - lo[1])
    if kind == "shed":
        return np.full_like(x, slope_light(-s * dv, c * dv, sun))
    south, north = v - lo[1], hi[1] - v
    gradient_v = np.where(south < north, 2 * dv, -2 * dv)
    gradient_u = 0
    if kind == "hip":
        du = 2 * rise / np.min(hi - lo)
        west, east = u - lo[0], hi[0] - u
        hip = du * np.minimum(west, east) < 2 * dv * np.minimum(south, north)
        gradient_u = np.where(hip, np.where(west < east, du, -du), 0)
        gradient_v[hip] = 0
    return slope_light(c * gradient_u - s * gradient_v, s * gradient_u + c * gradient_v, sun)


def roof_units(fit, x, y, above_base, roof):
    """Find compact, elevated returns completely inside a flat roof."""
    if fit["roof_type"] != "flat" or not fit["samples"]:
        return []
    height = above_base - fit["eave_height_m"]
    seen = roof & np.isfinite(height)
    noise = 1.4826 * np.median(np.abs(height[seen]))
    raised = seen & (height > max(0.3, 3 * noise)) & (height < 2.5)
    if not raised.any():
        return []
    interior = ndi.binary_erosion(seen)
    labels, _ = ndi.label(raised)
    angle = math.radians(fit["roof_azimuth_deg"])
    c, s = math.cos(angle), math.sin(angle)
    pitch = math.sqrt(abs((x[0, 1] - x[0, 0]) * (y[1, 0] - y[0, 0])))
    units = []
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        part = labels[sl] == i
        area = part.sum() * pitch**2
        if part.sum() < 2 or area > 24 or not interior[sl][part].all():
            continue
        east, north, dz = (a[sl][part] for a in (x, y, height))
        w = np.ptp(c * east + s * north) + pitch
        d = np.ptp(c * north - s * east) + pitch
        # Reject parapets, roof steps and irregular protrusions. Preserve
        # observed area when the equipment axes cross the sampling grid.
        fill = area / (w * d)
        if fill < 0.5 or max(w, d) > 3 * min(w, d) or np.std(dz) > 0.35:
            continue
        units.append(
            {
                "x": round(float(east.mean()), 3),
                "y": round(float(north.mean()), 3),
                "width_m": round(float(w * math.sqrt(fill)), 3),
                "depth_m": round(float(d * math.sqrt(fill)), 3),
                "height_m": round(float(np.median(dz)), 3),
            }
        )
    return units


def _fit(profile, z):
    # Huber reweighting limits the influence of chimneys and overhanging trees.
    weights = np.ones_like(z)
    for _ in range(5):
        x0 = np.average(profile, weights=weights)
        y0 = np.average(z, weights=weights)
        delta = profile - x0
        rise = np.sum(weights * delta * (z - y0)) / max(np.sum(weights * delta**2), 1e-8)
        base = y0 - x0 * rise
        errors = np.abs(z - base - profile * rise)
        weights = np.minimum(1, 0.35 / np.maximum(errors, 1e-6))
    return float(base), float(rise), float(np.mean(np.minimum(errors, 2)))


def fit_roof(polygon, x, y, heights):
    """Fit from sample coordinates inside a footprint and heights above ground.

    The azimuth denotes the horizontal ridge axis counterclockwise from +X.
    Return None when there is insufficient above-ground evidence.
    """
    x, y, z = map(np.asarray, (x, y, heights))
    ok = np.isfinite(z) & (z > 1.5)
    if ok.sum() < 8:
        return None
    xy = np.column_stack((x[ok], y[ok]))
    z = z[ok].astype(float)
    corners = np.array(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
    axes = np.diff(corners, axis=0)[:2]
    lengths = np.linalg.norm(axes, axis=1)
    order = np.argsort(-lengths)
    axes = (axes / lengths[:, None])[order]
    a, b = lengths[order] / 2
    azimuth = math.degrees(math.atan2(*axes[0][::-1])) % 180
    # The native shed rises along the left normal of its directed ridge.
    axis = np.array([math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth))])
    u, v = ((xy - corners.mean(axis=0)) @ np.array([axis, [-axis[1], axis[0]]]).T).T
    base = float(np.median(z))
    best = float(np.mean(np.minimum(np.abs(z - base), 2)))
    model = ("flat", base, base, azimuth)
    candidates = [("hip", np.minimum(a - np.abs(u), b - np.abs(v)) / b, azimuth)]
    for coord, span, angle in ((v, b, azimuth), (-u, a, azimuth + 90)):
        candidates.extend(
            [("gable", 1 - np.abs(coord) / span, angle), ("shed", (coord / span + 1) / 2, angle)]
        )
    for form, profile, angle in candidates:
        eave, rise, loss = _fit(profile, z)
        if form == "shed" and rise < 0:
            eave, rise = eave + rise, -rise
            angle = (angle + 180) % 360
        # A shallow noisy plane must improve on the flat model by 8 cm.
        if rise < 0.45 or eave < 1 or rise > max(2, 1.5 * b) or loss + 0.08 >= best:
            continue
        model = (form, eave, eave + rise, angle)
        best = loss + 0.08
    form, eave, ridge, angle = model
    return {
        "roof_type": form,
        "eave_height_m": round(eave, 3),
        "ridge_height_m": round(ridge, 3),
        "roof_azimuth_deg": round(angle, 3),
        "fit_mae_m": round(best - (0.08 if form != "flat" else 0), 3),
        "samples": int(ok.sum()),
    }
