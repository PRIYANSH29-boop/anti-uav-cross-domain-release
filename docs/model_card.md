# Model Card — Cascaded Anti-UAV Detection System (System B)

This card documents the version-of-record cascade evaluated in Patel, Hammad, Berardinelli and Qazi
(2026). It follows the standard model-card structure. Numbers are post-audit
(perceptual-hash, Hamming ≤ 5) and all cross-domain figures are zero-shot.

## Model details

- **Developers:** Priyansh Patel, Rawad Hammad, Nabeela Berardinelli and Nadeem Qazi, University of East London.
- **Type:** three-stage detection / verification / classification cascade of off-the-shelf components.
- **Stages and weights of record:**
  - Detector — YOLO11s, single "drone" class, 960 px (`models/yolo11s_combined_960_seed42_best.pt`).
  - Verifier (ValCNN) — ResNet-18, single logit, BCE, 128 px input, ImageNet
    normalisation (`models/valcnn_resnet18_best.pt`). Operating threshold 0.5.
  - Type classifier — EfficientNet-B0, fixed-/rotary-wing (`models/efficientnetb0_drone_best.pth`);
    the third "unknown" head is untrained and never fires.
  - A rule-based operator-priority module exists in the deployed system but is **not released** and is out of paper scope.
- **Weights:** not included in this repository.
- **License/contact:** code under the MIT licence (see `LICENSE`); contact priyanshp431@icloud.com.

## Intended use

- **In scope:** research on cross-domain robustness of detection cascades;
  benchmarking; reuse of the leakage-audit and per-stage evaluation protocol.
- **Out of scope:** operational counter-UAV deployment, interdiction decisions,
  any surveillance of identifiable people. The system is a research artifact, not
  a fielded detector, and is not released as a deployable end-to-end pipeline.

## Training data

- **Detector:** 5,513 images, 6 public sources (amateur_uav, a drone dataset,
  Avionicsdata Drone-vs-Bird, TIB-Net, Det-Fly, visible Halmstad). `dvb_lanzg`
  deduped to 0. Split 3,822 / 1,133 / 558.
- **Verifier:** drone/bird crops from the detection merge; bird negatives drawn
  from the two Drone-vs-Bird sources only — which is *why* novel-bird generalisation
  is the key risk.
- **Classifier:** ~6,013 fixed-/rotary-wing crops (reduced to ~5,997 after dedup);
  report the crop count, not the 6,388 source-image figure.

## Evaluation data

In-distribution held-out splits, plus zero-shot cross-domain sets entirely absent
from training: DUT Anti-UAV (detection); kakitamedia anchor, CUB-200-2011,
FBD-SV-2024 (verifier birds); Chongqing fixed-wing, Halmstad-V rotary-wing
(classifier types). Small samples carry Wilson 95% CIs.

## Metrics

| Stage | Metric | In-distribution | Cross-domain |
|---|---|---|---|
| Detector | mAP@0.5 (3 seeds) | 0.971 ± 0.002 | DUT 0.521 ± 0.016; Anti-UAV (RGB) 0.551 (2nd benchmark) |
| Verifier | bird suppression @0.5 | ~100% [95.4,100] | CUB 25.6% ± 9.0% (3 seeds); single-run 32.6% [27,39]; anchor 62.8% [52,73]; FBD 27.9% [17,43]* |
| Verifier | drone retention | 98.66% @0.837 [95.2,99.6] | 97.16% @0.5 / 94.47% @0.837 |
| Classifier | balanced acc | 99.71% ± 0.06 (3 seeds); de-leaked single-run 99.66% [98.5,99.8] | FW recall 91.7% [88.8,93.9]; RW 99.4% [97.7,99.8] |

\* FBD-SV-2024 (n=43) is underpowered and reported as directional only; CUB-200
(n=233) is the solid cross-domain measurement.

*Multi-seed status:* the verifier (CUB-200) and classifier (in-domain) are now
multi-seeded over {42,123,7} (`outputs/{verifier,classifier}_multiseed_summary.csv`).
The detector's cross-domain drop is confirmed on a second independent benchmark,
Anti-UAV RGB (`outputs/antiuav_crossdomain_eval.json`). The anchor/FBD bird sources
and the classifier's cross-domain per-class recall remain single-run.

## Ethical considerations

Counter-UAV detection is dual-use: the same pipeline that protects airports,
prisons, and crowds can be repurposed for persistent surveillance of lawful
airspace users and of people on the ground. Two points carry weight. First, the
documented cross-domain failures — near-blindness to small/novel targets, ~70% of
unfamiliar birds passed — mean a system deployed on the strength of its
in-distribution scores will generate false alarms and misses at rates those scores
conceal; acting on such outputs (e.g. to interdict an aircraft) without recognising
the gap risks real harm. Honest cross-domain reporting is therefore a safety
property. Second, all imagery is from public research datasets of drones and birds;
no personally identifiable information is processed and no face/person recognition
is added. Any operational use should be governed by proportionality, retention
limits, human oversight of automated alerts, and the privacy and aviation
regulations of the deploying jurisdiction.

## Caveats and recommendations

- Evaluation is single-camera, daytime, visible-spectrum only.
- The visual-coherence hypothesis is confounded (scale, resolution, task, and data
  breadth vary across stages simultaneously); treat as a hypothesis, not a law.
- The source-disjoint figure (0.584) is single-seed and a robustness bound, not a
  clip-disjoint result (per-frame sequence IDs were lost in the corpus merge).
