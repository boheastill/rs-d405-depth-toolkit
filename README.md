# D405 Short-Range Depth Toolkit

A small, runnable pipeline + validation harness for improving **Intel RealSense
D405** depth **density and accuracy** at close range, for object sizing /
measurement — with quantitative before/after metrics.

> **Honest scope, up front.** This repository runs on **synthetic depth frames
> that model the D405's close-range artifacts** — it is *not* captured from a
> real camera, and the numbers below are on that synthetic benchmark, not a
> measured result on anyone's hardware. What it demonstrates is the **pipeline
> architecture, the filter strategy, the depth-scale correctness handling, and
> a working accuracy-validation harness** — all of which plug directly into a
> real recording. Point it at your `.bag` (one adapter function, see below) and
> the identical code reports *your* real before/after numbers. It's an
> engineering-approach proof, not a claim of results on your camera.

## Why this exists

Close-range D405 output is **sparse and noisy**, and a naive per-pixel temporal
average leaves persistent holes and is biased by flying pixels. This toolkit
shows a principled alternative and, just as importantly, **measures the
difference** the way an accuracy spec should be measured.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate     # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
python src/run_demo.py
```

Outputs a metrics table to the console and writes `results/before_after.png`,
`results/error_map.png`, and `results/metrics.txt`.

## What the pipeline does

The step order mirrors the canonical **librealsense** post-processing chain, so
it maps 1:1 onto a real `pyrealsense2` pipeline:

```
to_disparity → spatial (edge-aware) → temporal (confidence fusion)
             → hole-filling → to_depth
```

Two choices carry the accuracy gain:

- **Filtering in the disparity (inverse-depth) domain.** Stereo depth noise is
  roughly uniform in disparity but grows ~z² in metres, so filtering in
  disparity treats near and far pixels correctly instead of over-smoothing the
  far field and under-smoothing the near field.
- **Outlier-rejecting, confidence-weighted temporal fusion** instead of a naive
  mean. Per pixel, samples further than `k·MAD` from the temporal median
  (flying pixels, dropouts) are rejected before averaging; each output pixel
  carries a **confidence** = kept-samples / frames. This is the single biggest
  win over a naive accumulator, and it's what keeps close-range **edges** — the
  thing object sizing depends on — honest.

Hole-filled pixels are **confidence-flagged as estimates**, never presented as
measurements, so downstream sizing can trust or down-weight them deliberately.

## The depth-units audit

RealSense depth is `uint16` in units of `depth_scale` metres. The **D405
default is 0.0001 m** (0.1 mm); the D435 is 0.001 m. Assuming the wrong one is a
**silent 10× error** — exactly the kind of "depth-units inconsistency" worth
auditing first. `run_demo.py` prints both so the failure is visible:

```
correct D405 scale (0.0001): MAE ~1.5 mm
wrong  D435 scale  (0.001) : MAE ~3585 mm   ← 10×, silent
```

## Results on the synthetic benchmark

Density is over the whole frame; accuracy (MAE) is scored on the **same pixel
set the naive baseline measured**, so hole-filling is credited on density
without inflating the accuracy comparison.

| method | density | MAE\* | 150 mm edge | 250 mm | 400 mm | 500 mm |
|---|---:|---:|---:|---:|---:|---:|
| Single raw frame | 66.8% | 3.4 | 0.9 | 1.7 | 2.6 | 4.2 |
| Naive temporal mean (current) | 94.0% | 1.5 | 1.6 | 1.5 | 0.9 | 1.6 |
| **Principled (this toolkit)** | **100.0%** | **1.5** | **1.2** | 1.5 | 1.5 | 1.6 |

Read honestly: the pipeline **recovers full density** (94% → 100%, the extra 6%
flagged as estimate) and **improves the hardest near-range edge** (150 mm box,
1.6 → 1.2 mm) at **parity on flat-region accuracy** — which is the right
trade-off for sizing, where object boundaries and coverage matter most.

![before/after](results/before_after.png)

## Plug in a real recording

`src/pipeline.py::load_bag` is the one adapter to fill in:

```python
import pyrealsense2 as rs
cfg = rs.config(); cfg.enable_device_from_file("your.bag", repeat_playback=False)
# read N depth frames -> raw_stack (uint16), depth_scale = sensor.get_depth_scale()
```

Everything downstream — fusion, spatial, hole-fill, metrics — runs unchanged.
Add a target of known size and `metrics.mae_mm` reports your real ±mm accuracy
per distance.

## Files

- `src/synthetic_d405.py` — D405-like scene + sensor model (documents each modelled artifact)
- `src/pipeline.py` — depth-scale handling, disparity-domain filtering, confidence fusion, hole-fill, `.bag` adapter stub
- `src/metrics.py` — density + per-distance ±mm accuracy vs ground truth
- `src/run_demo.py` — one-command before/after
- `docs/METHOD.md` — the approach, the trade-offs, and how it maps to a real D405 pipeline

## License

MIT — see `LICENSE`.

---

**Working with RealSense, industrial cameras, or bench-rig validation?** I build hardware-facing vision/depth pipelines and quantitative accuracy harnesses (with physical bench testing & supplier validation in Shenzhen when needed). **[3-day Feasibility Sprint ($750)](https://boheastill.com/sprint/?r=gh-rs-d405)** · **[hi@boheastill.com](mailto:hi@boheastill.com)** · **[boheastill.com](https://boheastill.com/?r=gh-rs-d405)**
