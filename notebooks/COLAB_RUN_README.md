# Colab run — ValCNN multi-source bird-suppression

Runs `scripts/valcnn_multisource_suppression.py` on the Colab GPU over 3 sources
(kakitamedia anchor + 2 new independent bird datasets). **Methodology unchanged**;
the only code change is `ROOT` now honours the `UAV_ROOT` env var so it can point
at the Drive mount in Colab.

## 1. Upload these to Drive (under `MyDrive/UAV_publication_2026/`)

The notebook's `DRIVE_ROOT` is set to `/content/drive/MyDrive/UAV_publication_2026`.
Keep the **exact relative paths** below. These are the read-only inputs; the two
new datasets are downloaded *inside Colab*, so you do NOT upload them.

**Weights note:** on Drive the `.pt` files live in `weights/` (not `models/`), but
the script expects `models/`. Cell 4 bridges this automatically by symlinking
`weights/<file>` → `models/<file>` for the two needed files — so just upload the
ResNet18 weights into the existing `weights/` folder. The old
`weights/valcnn_mobilenetv3.pth` is deliberately NOT linked, so it cannot load by
mistake; a size guard confirms ResNet18 resolved.

| Local path (this machine) | Drive path (`UAV_publication_2026/…`) | Why |
|---|---|---|
| `scripts/valcnn_multisource_suppression.py` | `scripts/valcnn_multisource_suppression.py` | the experiment (already wired with both new sources) |
| `models/valcnn_resnet18_best.pt` | **`weights/valcnn_resnet18_best.pt`** ← UPLOAD (only MobileNetV3 is there now) | the ResNet18 ValCNN being tested (model of record) |
| `models/yolo11s_combined_960_seed42_best.pt` | `weights/yolo11s_combined_960_seed42_best.pt` | detector — **already in your Drive**; just confirm it's in `weights/` |
| `datasets/valcnn/train/drone/` | `datasets/valcnn/train/drone/` | leak reference (train drones) |
| `datasets/valcnn/train/bird/` | `datasets/valcnn/train/bird/` | leak reference (train birds) |
| `datasets/valcnn/crossdomain_neg_raw/` | `datasets/valcnn/crossdomain_neg_raw/` | leak reference = **kakitamedia crops** (Session-12 anchor) |
| `datasets/crossdomain_bird_test/images/` | `datasets/crossdomain_bird_test/images/` | kakitamedia anchor **source images** |
| `datasets/crossdomain_bird_test/annotations/train.json` | `datasets/crossdomain_bird_test/annotations/train.json` | kakitamedia anchor annotations |

> Tip: zip `datasets/valcnn/train`, `datasets/valcnn/crossdomain_neg_raw`, and
> `datasets/crossdomain_bird_test` locally, upload, and unzip in Drive — far faster
> than uploading thousands of small files individually.

**Downloaded in Colab (do NOT upload):**
- CUB-200-2011 → fast.ai S3 mirror `https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz` (~1.1 GB)
- FBD-SV-2024 → figshare zip `https://ndownloader.figshare.com/files/50113731` (~1.79 GB)

## 2. Run the notebook

Open `notebooks/valcnn_multisource_colab.ipynb` in Colab (Runtime → GPU). Run cells
top to bottom. Cell 2 is the only one you may need to edit (`DRIVE_ROOT`). Cell 7
(preflight) must show no `MISSING` before you run cell 8.

## 3. Outputs

Written to `WORK_ROOT/outputs/` and copied back to `DRIVE_ROOT/outputs/`:
- `valcnn_multisource_table.csv` — per-source summary (the gradient table)
- `valcnn_multisource_suppression.csv` — per-crop scores + leak flags
- `valcnn_multisource_suppression.json` — full payload incl. leak-ref counts & per-species

**Paste the printed gradient table (cell 8 stdout) back here** and I'll write up the
per-source suppression @0.5 / @0.837 with Wilson CIs, per-species breakdown, leak-gate
drop counts (the independence proof), and flag any source with < ~30 clean crops.

## Dataset choices + licenses (for the paper)

| source | what | independence | license / citation |
|---|---|---|---|
| **fbd_sv2024** (NEW) | FBD-SV-2024 — small flying birds in outdoor surveillance video (1280×720, 25fps), birds typically 10–70 px. Best match to what the detector confuses with drones. | Surveillance-camera lineage, Dec 2023–May 2024; **not** WOSDETC/Drone-vs-Bird, not anti-drone, not dvb_*, not kakitamedia. | **CC BY 4.0**. figshare DOI `10.6084/m9.figshare.27377595.v1`. Cite: Sun et al., *FBD-SV-2024*, Scientific Data 12 (2025), `10.1038/s41597-025-04872-6`. |
| **cub200** (NEW) | Caltech-UCSD Birds 200-2011 — 11,788 photos, 200 species, mostly large/perched. Generic worst-case lower bound; expected to fire rarely. | Field ornithology photos; unrelated to any drone/anti-UAV dataset and to kakitamedia. | Non-commercial research/education use (Caltech terms; images are individually copyrighted). Cite: Wah et al., *CUB-200-2011*, Caltech CNS-TR-2011-001. |
| kakitamedia (anchor, kept) | Session-12 source | — | MIT (Distant Bird Detection / kakitamedia). |

### Caveats to report honestly
- **FBD frame sampling:** the dataset is video; to keep Wilson CIs valid (adjacent
  25fps frames aren't independent), the prep extracts **one bird-bearing frame per
  clip** (~hundreds of independent images). Documented as input prep, not a
  methodology change. Raise to N-per-clip later if more crops are needed.
- **CUB:** the detector (tuned for drone-sized objects) may not fire on large
  perched birds → possibly few/zero clean crops. If `n_clean < ~30` it's reported as
  **inconclusive** (too small), which is itself an honest finding.
- **Leak gate:** every new crop is pHash-checked (Hamming ≤5) against train
  birds/drones **and** the kakitamedia crops; the drop count per source is the
  quantitative independence proof.
