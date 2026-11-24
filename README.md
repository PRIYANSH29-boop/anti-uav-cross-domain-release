# Cross-Domain Evaluation of a Cascaded Anti-UAV Detection System

Evaluation code, frozen splits and result files for the paper **"Cross-Domain Evaluation of a
Cascaded Anti-UAV Detection System: Why Some Stages Generalise and Others Collapse"**
(Patel, Hammad, Berardinelli, Qazi; University of East London; AI-2026, 46th SGAI International
Conference on AI).

> **The finding in one line:** a deliberately standard detector -> bird-verifier -> type-classifier
> cascade fails *non-uniformly* on unseen data. The type classifier generalises (about 92-99%
> recall), the detector loses about half its mAP@0.5 zero-shot (0.97 -> 0.52, replicated on a
> second benchmark and modulated by target size), and the bird verifier falls from near 100% to
> about 30% suppression on novel species. A perceptual-hash leakage audit materially changed the
> in-distribution numbers.

This repository releases the **leakage-audit code, per-stage evaluation scripts, frozen split
manifests, result files and a model card**. It does **not** release a deployable end-to-end
detector. Trained weights and image datasets are not included.

## Headline results (leak-audited; multi-seeded where stated)

| Stage | In-distribution | Cross-domain |
|---|---|---|
| Detector (YOLO11s) | 0.971 +/- 0.002 mAP@0.5 (3 seeds) | DUT 0.521 +/- 0.016 (3 seeds); Anti-UAV RGB 0.551 (single seed, second benchmark) |
| Verifier (ResNet-18) | about 100% bird suppression | CUB-200 25.6% +/- 9.0% (3 seeds; single run 32.6%); anchor 62.8%; FBD-SV 27.9% (n=43, directional) |
| Classifier (EfficientNet-B0) | 99.71% +/- 0.06 balanced accuracy (3 seeds) | fixed-wing recall 91.7%, rotary-wing 99.4% (single run) |

All cross-domain results are zero-shot. Limitations: single-camera, daytime, visible-spectrum
only; the visual-coherence explanation is a confounded hypothesis; the source-disjoint in-domain
figure (0.584) is single-seed and not clip-disjoint. See `docs/model_card.md`.

## Repository layout

```
scripts/      leakage audit, dataset building, per-stage evaluation, figure scripts
notebooks/    Colab / local notebooks used for training and evaluation runs
outputs/      evaluation results (JSON / CSV) behind the reported numbers
manifests/    frozen train/val/test split lists (MANIFEST_SUMMARY.json has counts and hashes)
figures/      figures generated for the paper
docs/         model card
config.py, requirements.txt, LICENSE, CITATION.cff
```

`datasets/`, `models/`, `*.pt`, `*.pth` and large archives are git-ignored.

## Running the scripts

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Scripts resolve the project root from their own location. To use a different location, set the
`UAV_ROOT` environment variable. You must supply the image datasets yourself under `datasets/`
(sources and licences are listed in the paper and the model card).

## Where each result comes from

| Result | Script | Output |
|---|---|---|
| pHash leakage audit and threshold sensitivity | `scripts/phash_threshold_sensitivity.py` | `outputs/phash_threshold_sensitivity.csv` |
| Detector multi-seed summary | see note below | `outputs/detector_multiseed_summary.csv` |
| Verifier multi-seed | `scripts/verifier_multiseed.py` | `outputs/verifier_multiseed_summary.csv` |
| Classifier multi-seed | `scripts/classifier_multiseed.py` | `outputs/classifier_multiseed_summary.csv` |
| Second benchmark (Anti-UAV RGB) | `scripts/eval_crossdomain_antiuav.py` | `outputs/antiuav_crossdomain_eval.json` |
| Verifier cross-domain suppression | `scripts/valcnn_crossdomain_suppression.py` | `outputs/valcnn_crossdomain_suppression.csv` / `.json` |
| Per-species confidence intervals, calibration | scripts in `scripts/` | `outputs/perspecies_suppression_ci.csv`, `outputs/crossdomain_calibration.txt` |
| Cascade ablation | `scripts/cascade_ablation.py` | `outputs/cascade_ablation.csv` / `.json` |

Note: the detector multi-seed training script is not in this repository yet; only its summary
file is. Frozen splits in `manifests/` reproduce the 3,822 / 1,133 / 558 detector split.

## Licences and third-party material

- Code in this repository: MIT (see `LICENSE`).
- The datasets used (DUT Anti-UAV, Anti-UAV, TIB-Net, Det-Fly, Drone-vs-Bird, Halmstad, CUB-200-2011,
  FBD-SV-2024 and others) keep their own licences and are not redistributed here.
- The detector uses Ultralytics YOLO11, which has its own licence (AGPL-3.0 at the time of writing;
  check upstream before reusing weights or code).

## Citation

See `CITATION.cff`.

## Responsible use

Counter-UAV detection is dual-use. This repository is a research artifact for evaluation, not a
fielded system. Any operational use should include proportionality, retention limits, human
oversight of automated alerts, and compliance with privacy and aviation rules. See the ethics
section of `docs/model_card.md`.
