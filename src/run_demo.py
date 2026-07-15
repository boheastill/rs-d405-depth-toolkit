"""
One-command demo:  python src/run_demo.py

Generates a synthetic D405-like sequence, runs the client's current approach
(naive per-pixel temporal mean) and the principled pipeline, prints a
before/after metrics table, and saves visualisations to results/.

Honesty: numbers are on a *synthetic* benchmark that models D405 close-range
artifacts. They demonstrate that the method and the validation harness work;
they are not a measured result on the client's camera. Plug in a real .bag
(see pipeline.load_bag) to get real numbers with this same code.
"""
from __future__ import annotations
import os
import warnings
import numpy as np

# All-NaN slices are expected where a pixel has no valid temporal sample; the
# code handles them explicitly, so keep the client-facing output clean.
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(all="ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import synthetic_d405 as syn
import pipeline as pl
import metrics as mx

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def _fmt(x):
    return "  n/a " if x != x else f"{x:6.1f}"


def main():
    gt, stack = syn.simulate_stack(n_frames=12, seed=7)

    single = pl.to_metres(stack[0])                 # one raw frame
    naive = pl.naive_temporal_mean(stack)           # client's current approach
    principled, measured = pl.process(stack)        # this toolkit (+ measured mask)

    # Apples-to-apples accuracy: score every method on the SAME pixel set that
    # the naive baseline actually measured. Density is reported over the whole
    # frame separately, so hole-filling is credited without inflating accuracy.
    common = np.isfinite(naive) & (naive > 0)

    rows = [mx.report("Single raw frame", single, gt, mask=common),
            mx.report("Naive temporal mean (baseline)", naive, gt, mask=common),
            mx.report("Principled pipeline (this toolkit)", principled, gt, mask=common)]

    # --- table ---
    hdr = (f"{'method':36s} {'density':>8s} {'MAE(mm)*':>9s} "
           + " ".join(f"{k:>13s}" for k in mx.BANDS))
    lines = ["", "  density = whole frame;  MAE* = on the pixels the naive baseline measured (fair)",
             "", hdr, "-" * len(hdr)]
    for r in rows:
        line = (f"{r['name']:36s} {r['density']*100:7.1f}% {_fmt(r['mae_all'])}    "
                + " ".join(_fmt(r[k]) + "     " for k in mx.BANDS))
        lines.append(line)

    filled = float((~measured & (np.isfinite(principled) & (principled > 0))).mean())
    lines += ["",
              f"Density recovered by the pipeline: {mx.valid_density(naive)*100:.1f}% (naive) "
              f"-> {mx.valid_density(principled)*100:.1f}% (principled).",
              f"  of which {filled*100:.1f}% of the frame is hole-filled *estimate* "
              f"(confidence-flagged, not a measurement)."]

    # --- the depth-units audit (wrong scale -> ~10x error) ---
    wrong = pl.naive_temporal_mean(stack, depth_scale=0.001)  # D435 scale on D405
    lines += ["",
              "Depth-units audit (the 'inconsistency' to catch):",
              f"  correct D405 scale (0.0001): MAE {_fmt(mx.mae_mm(naive, gt))} mm",
              f"  wrong D435 scale   (0.001) : MAE {_fmt(mx.mae_mm(wrong, gt))} mm  <- 10x, silent"]

    report = "\n".join(lines)
    print(report)
    with open(os.path.join(OUT, "metrics.txt"), "w") as f:
        f.write(report + "\n")

    # --- visual before/after ---
    def _panel(ax, z, title):
        im = ax.imshow(np.where(np.isfinite(z), z, np.nan) * 1000,
                       cmap="turbo", vmin=100, vmax=550)
        ax.set_title(title, fontsize=10); ax.axis("off"); return im

    fig, axs = plt.subplots(2, 2, figsize=(9, 7))
    _panel(axs[0, 0], single, "Single raw frame (sparse, noisy)")
    _panel(axs[0, 1], naive, "Naive temporal mean (baseline)")
    _panel(axs[1, 0], principled, "Principled pipeline (this toolkit)")
    im = _panel(axs[1, 1], gt, "Ground truth")
    fig.colorbar(im, ax=axs, shrink=0.6, label="depth (mm)")
    fig.suptitle("D405 short-range depth: before / after (synthetic benchmark)", fontsize=12)
    fig.savefig(os.path.join(OUT, "before_after.png"), dpi=110, bbox_inches="tight")

    # error map
    fig2, axs2 = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, z, t in [(axs2[0], naive, "Naive |error|"), (axs2[1], principled, "Principled |error|")]:
        err = np.abs(z - gt) * 1000
        im2 = ax.imshow(err, cmap="magma", vmin=0, vmax=15); ax.set_title(t, fontsize=10); ax.axis("off")
    fig2.colorbar(im2, ax=axs2, shrink=0.8, label="abs error (mm)")
    fig2.savefig(os.path.join(OUT, "error_map.png"), dpi=110, bbox_inches="tight")

    print(f"\nSaved: results/before_after.png, results/error_map.png, results/metrics.txt")


if __name__ == "__main__":
    main()
