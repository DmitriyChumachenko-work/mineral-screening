"""Band ratios, masks and a weighted prospectivity score.

Sentinel-2 L2A surface reflectance, bands named as in the ESA product:
B02 blue, B03 green, B04 red, B8A narrow NIR, B11 SWIR-1 (1.61 um), B12 SWIR-2 (2.19 um).

Ratios used (common in the remote-sensing geology literature, e.g. van der Meer et al. 2014,
"Potential of ESA's Sentinel-2 for geological applications"):
- clay / hydroxyl  = B11 / B12  (Al-OH and Mg-OH absorption near 2.2 um lowers B12)
- ferric iron      = B04 / B02  (hematite, goethite: strong blue absorption)
- ferrous iron     = B12 / B8A + B03 / B04
"""
from __future__ import annotations

import numpy as np

WEIGHTS = {"clay": 0.40, "ferric": 0.35, "ferrous": 0.25}

# Sentinel-2 scene classification: 3 cloud shadow, 6 water, 8-9 cloud, 10 cirrus, 11 snow
BAD_SCL = (0, 1, 3, 6, 8, 9, 10, 11)


def _ratio(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    r[~np.isfinite(r) | (b <= 0)] = np.nan
    return r


def band_ratios(b: dict) -> dict:
    return {
        "clay": _ratio(b["B11"], b["B12"]),
        "ferric": _ratio(b["B04"], b["B02"]),
        "ferrous": _ratio(b["B12"], b["B8A"]) + _ratio(b["B03"], b["B04"]),
        "ndvi": _ratio(b["B8A"] - b["B04"].astype(np.float64), b["B8A"] + b["B04"].astype(np.float64)),
        "mndwi": _ratio(b["B03"] - b["B11"].astype(np.float64), b["B03"] + b["B11"].astype(np.float64)),
    }


def mask_surface(r: dict, scl=None, ndvi_max: float = 0.3, mndwi_max: float = 0.1) -> np.ndarray:
    """True where bare ground can be read: no vegetation, water, cloud or snow."""
    ok = np.isfinite(r["clay"]) & np.isfinite(r["ferric"]) & np.isfinite(r["ferrous"])
    ok &= np.nan_to_num(r["ndvi"], nan=1) <= ndvi_max
    ok &= np.nan_to_num(r["mndwi"], nan=1) <= mndwi_max
    if scl is not None:
        ok &= ~np.isin(scl, BAD_SCL)
    return ok


def robust_z(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 * MAD) over the masked pixels; outliers stay outliers."""
    v = x[mask]
    out = np.full(x.shape, np.nan)
    if v.size == 0:
        return out
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) or (np.std(v) or 1.0)
    out[mask] = (x[mask] - med) / mad
    return out


def prospectivity(r: dict, mask: np.ndarray, weights: dict = WEIGHTS) -> np.ndarray:
    """Weighted sum of positive robust z-scores; NaN outside the mask."""
    score = np.zeros(mask.shape)
    for name, w in weights.items():
        z = robust_z(r[name], mask)
        score += w * np.clip(np.nan_to_num(z), 0, None)
    score[~mask] = np.nan
    return score
