"""
Synthetic D405-like depth generator.

IMPORTANT (honesty): this is *synthetic* data that models the artifacts a
RealSense D405 shows at close range — it is NOT captured from a real camera.
Its purpose is to give the pipeline and the validation harness something to run
on and to prove the *method*. Point the same pipeline at a real `.bag`
(see `pipeline.load_bag` stub) and the identical metrics apply.

The sensor model reproduces four real D405 close-range behaviours:
  1. Range-dependent noise: stereo depth error grows ~ z^2 (noise is uniform in
     the disparity/inverse-depth domain, which is why we filter there).
  2. Sparsity: a fraction of pixels return no depth (invalid = 0), worse at
     close range and near depth discontinuities — the "sparse at close range"
     the client reported.
  3. Flying pixels: near depth edges, some pixels take an interpolated value
     between foreground and background. These are *outliers* a naive mean will
     not reject.
  4. Quantisation: depth is stored as uint16 in units of `depth_scale` metres
     (D405 default 0.0001 m = 0.1 mm), the source of the "depth-units
     inconsistency" bug when the wrong scale is assumed.
"""
from __future__ import annotations
import numpy as np

# D405 default depth scale: raw_uint16 * DEPTH_SCALE = metres. (D435 is 0.001 —
# assuming the wrong one gives a 10x error; demonstrated in run_demo.)
DEPTH_SCALE_D405 = 0.0001

H, W = 240, 320


def ground_truth_scene() -> np.ndarray:
    """A static scene: background plane + three boxes at known close ranges.

    Returns depth in METRES, float32, shape (H, W). Distances are chosen in the
    D405 short-range band so 'sizing' accuracy is what matters.
    """
    z = np.full((H, W), 0.500, np.float32)          # background plane @ 500 mm
    z[40:150, 40:150] = 0.150                        # near box   @ 150 mm
    z[60:180, 170:270] = 0.250                       # mid box    @ 250 mm
    z[150:210, 90:230] = 0.400                       # low box    @ 400 mm
    return z


def _z_noise_std(z: np.ndarray) -> np.ndarray:
    """Range-dependent depth noise std (metres). ~ k * z^2, stereo-like."""
    k = 0.020  # ~0.45 mm @ 150 mm, ~5 mm @ 500 mm — realistic close-range order
    return k * z * z


def _edge_mask(z: np.ndarray) -> np.ndarray:
    """Pixels adjacent to a depth discontinuity (where flying pixels live)."""
    gx = np.abs(np.diff(z, axis=1, prepend=z[:, :1]))
    gy = np.abs(np.diff(z, axis=0, prepend=z[:1, :]))
    return (gx + gy) > 0.03  # 30 mm jump


def _persistent_invalid(gt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Regions that fail in *every* frame — the real reason a naive temporal
    mean cannot reach full density. Models textureless / specular / occluded
    patches (low-confidence stereo) that a per-frame average never recovers.
    """
    mask = np.zeros(gt.shape, bool)
    for _ in range(6):                                   # a few dead patches
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        ry, rx = rng.integers(8, 22), rng.integers(8, 22)
        y0, y1 = max(0, cy - ry), min(H, cy + ry)
        x0, x1 = max(0, cx - rx), min(W, cx + rx)
        mask[y0:y1, x0:x1] = True
    return mask


def simulate_frame(gt, rng, persistent) -> np.ndarray:
    """One noisy D405-like frame as raw uint16 (0 = invalid), given GT metres."""
    z = gt.copy()

    # (1) range-dependent gaussian noise
    z = z + rng.normal(0.0, 1.0, z.shape).astype(np.float32) * _z_noise_std(gt)

    # (3) flying pixels near edges: a minority of frames snap the pixel to a
    #     wrong depth (foreground<->background bleed). Because it hits only some
    #     frames, a median/MAD fusion rejects it; a naive mean is biased by it.
    edges = _edge_mask(gt)
    fly = edges & (rng.random(z.shape) < 0.30)
    z[fly] = float(gt.mean())                            # hard flying-pixel value

    # (2) sparsity: persistent dead regions + per-frame random dropouts
    close_bias = np.clip(0.20 * (0.400 / np.maximum(gt, 0.05)), 0, 0.6)
    p_invalid = 0.04 + close_bias + 0.20 * edges
    invalid = (rng.random(z.shape) < p_invalid) | persistent

    # (4) quantise to depth units; invalid -> 0
    raw = np.round(z / DEPTH_SCALE_D405).astype(np.uint16)
    raw[invalid] = 0
    raw[z <= 0] = 0
    return raw


def simulate_stack(n_frames: int = 10, seed: int = 7):
    """Return (gt_metres, raw_stack[n,H,W] uint16). Static scene; noise is
    partly i.i.d. and partly persistent (correlated), like a real sensor."""
    rng = np.random.default_rng(seed)
    gt = ground_truth_scene()
    persistent = _persistent_invalid(gt, rng)
    stack = np.stack([simulate_frame(gt, rng, persistent) for _ in range(n_frames)])
    return gt, stack
