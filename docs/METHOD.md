# D405 Short-Range Depth: Method & Approach

**Bohea** · engineering-approach note for RealSense D405 depth accuracy / sizing

> Scope, stated plainly: this note and the accompanying code run on **synthetic
> depth that models D405 close-range artifacts**, built before access to the
> real camera. It demonstrates the *method and the validation harness*; it is
> not a measured result on real hardware. The same pipeline runs unchanged on a
> real `.bag`.

---

## 1. The problem, restated

Close-range D405 depth for object sizing has three failure modes that a sizing
pipeline must survive:

1. **Sparsity** — a fraction of pixels return no depth, worst at close range and
   on low-texture / specular / occluded regions, which fail *persistently* (a
   per-frame average never recovers them).
2. **Noise** — range-dependent; a stereo sensor's depth error grows roughly with
   the square of distance.
3. **Flying pixels** — near depth discontinuities, pixels bleed between
   foreground and background. These are *outliers*, and object **edges** — which
   define measured size — are exactly where they live.

A naive per-pixel temporal mean (a common first pass) helps with (2) but leaves
(1) as holes and is *biased* by (3).

## 2. The pipeline

The order mirrors the canonical librealsense post-processing chain, so it drops
onto a real `pyrealsense2` pipeline unchanged.

```mermaid
flowchart LR
    RAW["raw uint16 frames<br/>(× N)"] --> SC["depth-scale → metres<br/>(D405 = 0.0001 m)"]
    SC --> DISP["to disparity<br/>(1/depth)"]
    DISP --> TEMP["temporal fusion<br/>MAD outlier reject<br/>+ confidence"]
    TEMP --> SPAT["spatial<br/>edge-aware"]
    SPAT --> HOLE["hole-fill<br/>(flagged estimate)"]
    HOLE --> DEPTH["to depth (metres)"]
    DEPTH --> VAL["validate:<br/>density + ±mm / range"]
    classDef k fill:#0b3d2e,stroke:#12ba7a,color:#eafff5;
    class TEMP,SPAT k;
```

### Two decisions that carry the accuracy

- **Filter in the disparity (inverse-depth) domain.** Noise is roughly uniform
  in disparity but ~z² in metres. Filtering in disparity applies the right
  amount of smoothing at every range instead of over-smoothing the far field
  and under-smoothing the near field.
- **Outlier-rejecting, confidence-weighted temporal fusion.** For each pixel,
  reject samples beyond `k·MAD` of the temporal median (flying pixels,
  dropouts), average the rest, and emit a confidence = kept / N. This is what
  protects edges — and edges are what sizing measures.

## 3. Correctness before cleverness: the depth-units audit

RealSense depth is `uint16 × depth_scale` metres. **D405 = 0.0001 m**, D435 =
0.001 m. Assuming the wrong scale is a **silent 10× error** — no crash, just
wrong millimetres. Auditing this first (the harness prints both) is cheaper than
any filter tuning and is the first thing I'd check on a real integration.

## 4. Validation the way an accuracy spec should be measured

The harness reports, against known ground truth:

- **valid-pixel density** (whole frame), and
- **mean absolute error in mm, per distance band** — scored on the *same pixel
  set* competing methods both measured, so hole-filling is credited on density
  without inflating the accuracy comparison.

On the synthetic benchmark the pipeline recovers full density (94% → 100%, the
extra flagged as estimate) and improves the hardest near-range edge (1.6 → 1.2
mm) at parity on flat regions — the right trade-off for sizing.

## 5. On a real D405

Fill one adapter (`pipeline.load_bag`): read N frames from your `.bag`, take
`depth_scale` from the sensor, and the rest runs unchanged. Add a target of
known size and the same functions report your real ±mm accuracy per range. The
tuning that's sensor- and scene-specific — filter magnitudes, MAD threshold,
frame count vs latency — is what we'd set together against your data and your
latency budget.

---

*Bohea · backend/systems engineer at a robotics company (ROS), industrial HMI
background. This note is an engineering approach shared openly, not a claim of
delivered results.*
