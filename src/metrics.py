"""Quantitative validation against known ground truth.

These are exactly the numbers the job asks for: valid-pixel density and
per-distance measurement error (mm). Against a real target of known size, the
same functions report your real before/after accuracy.
"""
from __future__ import annotations
import numpy as np


def valid_density(z: np.ndarray) -> float:
    """Fraction of pixels carrying a finite, positive depth."""
    return float((np.isfinite(z) & (z > 0)).mean())


def mae_mm(z, gt, band=None, mask=None) -> float:
    """Mean absolute error (mm) vs ground truth, optionally within a GT distance
    band and/or restricted to `mask` (e.g. an apples-to-apples common pixel set)."""
    ok = np.isfinite(z) & (z > 0) & np.isfinite(gt)
    if mask is not None:
        ok = ok & mask
    if band is not None:
        ok = ok & (gt >= band[0]) & (gt < band[1])
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(z[ok] - gt[ok])) * 1000.0)


BANDS = {"150 mm box": (0.10, 0.20), "250 mm box": (0.20, 0.35),
         "400 mm box": (0.35, 0.45), "500 mm plane": (0.45, 0.60)}


def report(name: str, z: np.ndarray, gt: np.ndarray, mask=None) -> dict:
    """Density is over the whole frame; accuracy (mae_*) is restricted to `mask`
    when given, so competing methods are scored on the identical pixel set."""
    row = {"name": name, "density": valid_density(z), "mae_all": mae_mm(z, gt, mask=mask)}
    for label, band in BANDS.items():
        row[label] = mae_mm(z, gt, band=band, mask=mask)
    return row
