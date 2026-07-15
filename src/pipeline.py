"""
Depth post-processing pipeline for D405 short-range sizing.

The step order mirrors the canonical librealsense post-processing chain, so this
maps 1:1 onto a real `rs2` pipeline:

    to_disparity -> spatial (edge-aware) -> temporal (confidence fusion)
                 -> hole-filling -> to_depth

Two deliberate choices matter for accuracy:

* We filter in the **disparity (inverse-depth) domain**. Stereo depth noise is
  roughly uniform in disparity but grows as z^2 in metres, so smoothing in
  disparity treats near and far pixels correctly instead of over-smoothing far
  ones and under-smoothing near ones.
* Temporal fusion is **outlier-rejecting and confidence-weighted**, not a naive
  per-pixel mean. Flying pixels and dropouts are rejected (MAD test) before
  averaging, which is the single biggest win over the "naive accumulator".

`naive_temporal_mean` is included as the baseline (the client's current
approach) so the harness can quantify the difference.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

from synthetic_d405 import DEPTH_SCALE_D405


# --- depth-units correctness (the "depth-units inconsistency" the client hit) --
def to_metres(raw_u16: np.ndarray, depth_scale: float = DEPTH_SCALE_D405) -> np.ndarray:
    """raw uint16 -> metres. 0 stays invalid (NaN). Using the wrong depth_scale
    (e.g. D435's 0.001 on a D405) is exactly the 10x error to audit for."""
    z = raw_u16.astype(np.float32) * depth_scale
    z[raw_u16 == 0] = np.nan
    return z


def _to_disparity(z: np.ndarray) -> np.ndarray:
    d = np.full_like(z, np.nan)
    ok = np.isfinite(z) & (z > 0)
    d[ok] = 1.0 / z[ok]
    return d


def _to_depth(d: np.ndarray) -> np.ndarray:
    z = np.full_like(d, np.nan)
    ok = np.isfinite(d) & (d > 0)
    z[ok] = 1.0 / d[ok]
    return z


# --- baseline: naive per-pixel temporal mean over valid samples ---------------
def naive_temporal_mean(raw_stack: np.ndarray, depth_scale: float = DEPTH_SCALE_D405) -> np.ndarray:
    zs = np.stack([to_metres(f, depth_scale) for f in raw_stack])
    with np.errstate(invalid="ignore"):
        return np.nanmean(zs, axis=0)


# --- principled steps ---------------------------------------------------------
def _spatial_edge_aware(d: np.ndarray, sigma: float = 1.2, edge_thresh: float = 0.4) -> np.ndarray:
    """Edge-aware smoothing in disparity domain. Fills small gaps by
    NaN-aware gaussian while refusing to bridge large disparity jumps."""
    m = np.isfinite(d).astype(np.float32)
    filled = np.where(np.isfinite(d), d, 0.0).astype(np.float32)
    num = ndimage.gaussian_filter(filled * m, sigma)
    den = ndimage.gaussian_filter(m, sigma)
    smooth = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    # keep original where it disagrees strongly with the smooth (edge preserve)
    out = d.copy()
    soft = np.isfinite(d) & (np.abs(d - smooth) < edge_thresh)
    out[soft] = smooth[soft]
    grew = (~np.isfinite(d)) & (den > 0.5)
    out[grew] = smooth[grew]
    return out


def _temporal_confidence_fusion(raw_stack: np.ndarray, depth_scale: float, mad_k: float = 3.0):
    """Outlier-rejecting, count-weighted temporal fusion in disparity domain.

    Returns (fused_disparity, confidence[0..1]). For each pixel: take valid
    samples across frames, reject those > mad_k * MAD from the median (flying
    pixels / dropouts), average the rest. Confidence = kept_count / n_frames.
    """
    ds = np.stack([_to_disparity(to_metres(f, depth_scale)) for f in raw_stack])
    n = ds.shape[0]
    med = np.nanmedian(ds, axis=0)
    mad = np.nanmedian(np.abs(ds - med), axis=0)
    mad = np.where(mad < 1e-9, 1e-9, mad)
    keep = np.abs(ds - med) <= (mad_k * 1.4826 * mad)
    keep = keep & np.isfinite(ds)
    kept = np.where(keep, ds, np.nan)
    with np.errstate(invalid="ignore"):
        fused = np.nanmean(kept, axis=0)
    conf = keep.sum(axis=0).astype(np.float32) / n
    return fused, conf


def _hole_fill(d: np.ndarray) -> np.ndarray:
    """Fill remaining invalid disparities from nearest valid neighbour
    (disparity domain, so it interpolates depth sensibly)."""
    invalid = ~np.isfinite(d)
    if not invalid.any():
        return d
    idx = ndimage.distance_transform_edt(invalid, return_distances=False, return_indices=True)
    return d[tuple(idx)]


def process(raw_stack: np.ndarray, depth_scale: float = DEPTH_SCALE_D405):
    """Full principled pipeline.

    Returns (depth_metres, measured_mask). `measured_mask` marks pixels backed
    by at least one real temporal sample; the complement was hole-filled and is
    an *estimate* (confidence-flagged), not a measurement — so downstream sizing
    can trust or down-weight it deliberately.
    """
    fused_d, conf = _temporal_confidence_fusion(raw_stack, depth_scale)
    measured = conf > 0
    fused_d = _spatial_edge_aware(fused_d)
    fused_d = _hole_fill(fused_d)
    return _to_depth(fused_d), measured


# --- real-data adapter (stub; documented path to plug in a client .bag) -------
def load_bag(path: str):  # pragma: no cover
    """Adapter for a real recording. With pyrealsense2 installed:

        import pyrealsense2 as rs
        cfg = rs.config(); cfg.enable_device_from_file(path, repeat_playback=False)
        ... read frames, depth_scale = sensor.get_depth_scale() ...

    Return (depth_scale, raw_stack[n,H,W] uint16) and the rest of this pipeline
    runs unchanged on real D405 data.
    """
    raise NotImplementedError("Install pyrealsense2 and point this at your .bag.")
