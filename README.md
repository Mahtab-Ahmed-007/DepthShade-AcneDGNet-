<div align="center">

# DepthShade-AcneDGNet+

### A Grade-IV-focused, multi-architecture acne severity research framework inspired by AcneDGNet

![Platform](https://img.shields.io/badge/Platform-Kaggle%20Notebook-20BEFF)
![Framework](https://img.shields.io/badge/Framework-PyTorch-ee4c2c)
![Backbones](https://img.shields.io/badge/Backbones-7%20upgraded%20%2B%20RGB%20reference-7b61a8)
![Task](https://img.shields.io/badge/Task-Four--grade%20acne%20grading-2ea44f)
![Status](https://img.shields.io/badge/Status-Research%20prototype-orange)

**Research question:** Can multi-scale lesion cues, relative geometry/shading features, ordinal supervision, and validation-controlled Grade-IV calibration improve sensitivity to very severe acne without making false-positive predictions unacceptable?

[Architecture](docs/ARCHITECTURE.md) · [Results](docs/EXPERIMENTAL_RESULTS.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Model Card](docs/MODEL_CARD.md) · [Notebook](notebooks/ACNE_PROJECT.ipynb)

</div>

> **Research-only notice.** This repository is an experimental implementation for academic research. It is not a medical device, is not clinically validated, and must not be used to diagnose, triage, or recommend treatment for real people.

---

## At a glance

DepthShade-AcneDGNet+ adapts the broad design philosophy of the published AcneDGNet—hierarchical image features, a feature pyramid, lesion-aware local information, and severity grading—then investigates a more Grade-IV-oriented learning pipeline.

| Research component | Current implementation |
|---|---|
| Dataset | Layered-Labs ACNE04 snapshot: 1,457 facial images, Hayashi grades, 18,983 lesion boxes |
| Backbone study | 7 upgraded CNN/Transformer variants + one RGB Swin-S reference |
| Input | RGB reference; upgraded models use RGB + relative geometry + shading (5 channels) |
| Multi-scale representation | Four-stage backbone features + 256-channel FPN |
| Lesion cues | Fine/coarse dense heatmap and box-size head |
| Grade outputs | Four-class classifier + three-threshold CORAL ordinal head |
| Auxiliary task | Log lesion-count regression |
| Grade-IV focus | Class-weighted focal loss, asymmetric downgrade cost, validation-only calibration |
| Stability | AdamW, warm-up/cosine schedule, AMP, gradient accumulation, EMA, early stopping |
| Model combination | Temperature scaling, constrained blending, out-of-fold logistic stacking |
| Evaluation | Per-class metrics, Grade-IV PR/ROC, specificity, QWK, MAE, bootstrap intervals, McNemar comparisons |

### Best observed operating points in the supplied Fold-0 experiment

<details open>
<summary><strong>Highest Grade-IV sensitivity — M7 RegNetY-032</strong></summary>

- **Grade-IV recall:** 96.15% (25/26)
- Grade-IV precision: 69.44%
- Grade-IV F1: 80.65%
- Overall accuracy: 79.11%
- Grade-IV errors: 11 false positives and 1 false negative

This is a high-sensitivity operating point. It catches more Grade-IV cases but also flags more non-Grade-IV cases as Grade IV.
</details>

<details open>
<summary><strong>Best balanced single-model result — M5 ConvNeXt-Small</strong></summary>

- Grade-IV recall: 84.62% (22/26)
- **Grade-IV precision: 88.00%**
- **Grade-IV F1: 86.27%**
- **Overall accuracy: 85.27%**
- Grade-IV errors: 3 false positives and 4 false negatives

This is the strongest balance of Grade-IV precision/F1 and overall accuracy in the exported run.
</details>

![Recomputed Grade-IV comparison](results/grade_iv_tradeoff.png)

**Important:** These are results from one ACNE04 Fold-0 run. They are not a controlled head-to-head comparison against the published AcneDGNet. The paper's ACNE04 evaluation uses AGS relabeling; this run uses the dataset card's Hayashi `level` labels. See [the comparison and caveats](docs/EXPERIMENTAL_RESULTS.md#published-acnedgnet-reference).

---

## Contents

- [1. Motivation and research goal](#1-motivation-and-research-goal)
- [2. Relationship to original AcneDGNet](#2-relationship-to-original-acnedgnet)
- [3. Proposed architecture](#3-proposed-architecture)
- [4. Model zoo](#4-model-zoo)
- [5. Grade-IV-focused learning](#5-grade-iv-focused-learning)
- [6. Dataset and split](#6-dataset-and-split)
- [7. Experimental results](#7-experimental-results)
- [8. What is improved and what remains unproven](#8-what-is-improved-and-what-remains-unproven)
- [9. Run on Kaggle](#9-run-on-kaggle)
- [10. Output artifacts](#10-output-artifacts)
- [11. Reproducibility and known issues](#11-reproducibility-and-known-issues)
- [12. Limitations, ethics, and responsible use](#12-limitations-ethics-and-responsible-use)
- [13. Roadmap for a stronger research paper](#13-roadmap-for-a-stronger-research-paper)
- [14. References](#14-references)

## 1. Motivation and research goal

Acne severity grading is an ordered four-class problem. Grade IV is particularly important because it represents very severe acne in the dataset label scheme and is under-represented in the supplied training data. A model can obtain a high overall accuracy while missing a meaningful fraction of Grade-IV cases. Conversely, a model can raise Grade-IV recall by over-predicting Grade IV and generating many false positives.

The project therefore treats Grade-IV evaluation as a **multi-objective problem**:

1. Increase Grade-IV recall.
2. Maintain useful Grade-IV precision and specificity.
3. Improve Grade-IV F1 and area under the precision-recall curve.
4. Preserve overall four-class accuracy, macro-F1, balanced accuracy and quadratic weighted kappa (QWK).
5. Reduce severe grade downgrades, especially Grade IV predicted as Grade I or II.

The intended contribution is not simply to increase the weight of Grade IV. It explores additional visual signals, multi-scale lesion representations, ordinal objectives, auxiliary supervision, calibration and diverse backbone architectures.

## 2. Relationship to original AcneDGNet

The reference paper is:

> Gao et al., “Evaluation of an acne lesion detection and severity grading model for Chinese population in online and offline healthcare scenarios,” *Scientific Reports*, 15, 1119 (2025). [https://doi.org/10.1038/s41598-024-84670-z](https://doi.org/10.1038/s41598-024-84670-z)

### 2.1 Original architecture

The paper describes three major components:

1. **Feature extraction:** Swin Transformer features with a feature pyramid architecture.
2. **Lesion detection:** a Region Proposal Network (RPN) proposes local acne regions and predicts the location and category of four lesion types: comedones, papules, pustules and nodules/cysts. The paper uses an NWD-based bounding-box regression objective to better handle small lesions.
3. **Severity grading:** multi-scale feature maps are combined with lesion-aware regional features to predict the image-level acne grade.

### 2.2 What this repository changes

| Component | Published AcneDGNet | DepthShade-AcneDGNet+ |
|---|---|---|
| Feature extractor | Swin Transformer | Swin-S, Swin-Base, MaxViT, PVTv2, ConvNeXt, EfficientNetV2, RegNetY |
| Feature pyramid | FPN | Four-level FPN with 256-channel projections |
| Input | RGB image | RGB baseline; proposed models add relative geometry and shading channels |
| Lesion module | RPN with four lesion categories | Custom two-heatmap dense lesion cue head + width/height prediction |
| Large-lesion cue | Explicit lesion categories in paper | Bounding-box-area proxy heatmap; not a verified nodule/cyst class label |
| Severity head | Global + lesion-aware regional features | Global average/max pooling + 18-value spatial lesion descriptor |
| Ordinal learning | Not described as a separate CORAL head | Three-threshold CORAL head plus four-class head |
| Auxiliary task | Detection + grading | Lesion heatmap/size + lesion-count regression + grading |
| Grade-IV handling | Paper's reported grading procedure | Grade-IV-oriented focal/ordinal loss and validation-only decision calibration |
| Model selection | Published single AcneDGNet | Seven model variants + calibration/stacking ensembles |

**Implementation boundary:** this repository is inspired by AcneDGNet's high-level design, but it does not reproduce the original RPN or four-category detector. The custom large-lesion heatmap is generated from a relative bounding-box area threshold. It should be described as a *large-lesion proxy*, not dermatologist-confirmed nodule/cyst supervision. The project's `M0` is an RGB Swin-S reference baseline, not the original authors' released model and not a validated reproduction of AcneDGNet.

For exact details, see [Architecture and Methodology](docs/ARCHITECTURE.md).

## 3. Proposed architecture

```mermaid
flowchart TD
    A[Input facial image] --> B[RGB channels]
    A --> C[Depth Anything V2 relative depth]
    A --> D[Intrinsic shading cue]
    C --> E[Local depth residual]
    B --> F[5-channel input: RGB + geometry + shading]
    C --> F
    D --> F
    E --> F
    F --> G[Backbone: Swin / MaxViT / PVTv2 / ConvNeXt / EfficientNet / RegNet]
    G --> H[Four hierarchical feature maps]
    H --> I[Feature Pyramid Network]
    I --> J[Fine lesion branch: P2 + P3]
    I --> K[Coarse / large-lesion proxy: P3 + P4]
    J --> L[Dense heatmap and box-size head]
    K --> L
    I --> M[Global multi-scale feature map]
    L --> N[Lesion-aware local descriptor]
    M --> O[Global/local feature fusion]
    N --> O
    O --> P[Channel + spatial attention]
    P --> Q[4-class severity head]
    P --> R[CORAL ordinal head]
    P --> S[Lesion-count regression head]
    Q --> T[Combined calibrated Grade I-IV probabilities]
    R --> T
```

### 3.1 Five-channel representation

The upgraded image tensor has five channels:

| Channel | Meaning | How it is produced | Interpretation limit |
|---|---|---|---|
| 1–3 | RGB | Original photograph | Affected by camera, light, framing and compression |
| 4 | Geometry cue | Relative monocular depth blended with a local depth-residual map | Not metric depth or true skin topography |
| 5 | Shading cue | LAB-lightness residual at two Gaussian scales plus smoothed gradient magnitude | Image-derived appearance feature, not physical lesion height |

The saved run log confirms that `Depth-Anything-V2-Small` was loaded and used to precompute depth maps for the 1,457 images. The notebook includes a fallback if the depth model cannot be loaded; a strict reproduction should record whether that fallback ran.

### 3.2 Multi-scale backbone and FPN

The backbone adapter extracts the last four hierarchical feature stages. The FPN maps them to a common channel width and uses top-down upsampling/addition so small local cues and larger contextual information can be fused. Input resolution is 224 for M0/M1 and 384 for M2–M7, with model-specific batch sizes.

### 3.3 Lesion-aware dense head

The lesion head uses two complementary branches:

- **Fine-scale branch:** P2/P3 features processed with ordinary convolutions.
- **Coarse branch:** P3/P4 features processed with dilated convolutions to create a larger-receptive-field cue.

The fused head predicts two heatmap channels and normalized box width/height. Channel 0 represents all annotated lesion centers. Channel 1 emphasizes larger boxes using a relative-area threshold. It does not predict the four original AcneDGNet lesion categories.

### 3.4 Global/local fusion and output heads

The four FPN maps are resized and fused into a global map. This is combined with lesion features and heatmap probabilities. The upgraded variants apply channel attention and a residual spatial gate. An 18-dimensional lesion spatial descriptor is projected to 64 dimensions and concatenated with global average and max pooled features.

The shared representation has three heads:

- four-class grade classifier;
- three-threshold CORAL ordinal classifier;
- log lesion-count regression head.

For the proposed models, the final class distribution combines softmax and ordinal probability distributions using a 0.75/0.25 mixture.

## 4. Model zoo

The uploaded notebook defines eight neural model configurations: one RGB reference plus seven upgraded variants.

| ID | Backbone | Family | Channels | Resolution | Batch size |
|---|---|---|---:|---:|---:|
| M0 | Swin-Small | Transformer reference | 3 | 224 | 16 |
| M1 | Swin-Small | Transformer | 5 | 224 | 16 |
| M2 | Swin-Base | Transformer | 5 | 384 | 8 |
| M3 | MaxViT-Tiny | Hybrid CNN/Transformer | 5 | 384 | 8 |
| M4 | PVTv2-B2 | Pyramid Transformer | 5 | 384 | 12 |
| M5 | ConvNeXt-Small | CNN | 5 | 384 | 8 |
| M6 | EfficientNetV2-S | CNN | 5 | 384 | 12 |
| M7 | RegNetY-032 + SE-style channel attention | CNN | 5 | 384 | 12 |

Fallback model names are configured in Cell 9. Always inspect the runtime log for the active backbone; fallback activation should be recorded before results are compared.

Two additional prediction configurations are created from the neural models:

- **M8a:** seven-model DepthShade meta-ensemble without Grade-IV decision calibration.
- **M8b:** seven-model DepthShade meta-ensemble with validation-only Grade-IV calibration.
- **M9:** full eight-model RGB + DepthShade calibrated ensemble.

## 5. Grade-IV-focused learning

The proposed objective is deliberately multi-task and ordinal:

\[
\mathcal{L}_{total}=\mathcal{L}_{grade}+\lambda_{coral}\mathcal{L}_{coral}+\lambda_{hm}\mathcal{L}_{heatmap}+\lambda_{box}\mathcal{L}_{box}+\lambda_{count}\mathcal{L}_{count}.
\]

- **Class-weighted focal classification:** emphasizes hard examples and reduces dominance by frequent classes.
- **Asymmetric Grade-IV downgrade penalty:** adds extra penalty when true Grade-IV samples are predicted as a lower severity.
- **CORAL ordinal supervision:** models the order among the four severity grades using three cumulative thresholds.
- **Heatmap focal loss:** supervises lesion-centered heatmaps only for images with box annotations.
- **NWD-inspired box-size regression:** uses a normalized Wasserstein-style term and an IoU-style blend for the upgraded variants.
- **Lesion-count regression:** uses masked Smooth-L1 loss on log lesion counts where count labels are available.
- **EMA:** averages model weights over training steps to smooth the parameter trajectory.

Selected configuration: AdamW, learning rate `1e-4`, backbone learning-rate multiplier `0.4`, weight decay `0.015`, 3 warm-up epochs, maximum 28 epochs, minimum 10 epochs, early-stopping patience 9, gradient accumulation 2, mixed precision, EMA decay `0.992`, and four-view test-time augmentation.

The Grade-IV decision multiplier and ensemble weights are fitted using validation predictions. Test data are used for final evaluation, not for threshold selection in the documented pipeline.

## 6. Dataset and split

The experiment loads [`Layered-Labs/ACNE04`](https://huggingface.co/datasets/Layered-Labs/ACNE04), a 1,457-image package of the ACNE04 corpus with four-level Hayashi `level` labels, 18,983 lesion bounding boxes, and original fold membership.

| Split | Images | Grade I | Grade II | Grade III | Grade IV | Boxes |
|---|---:|---:|---:|---:|---:|---:|
| Train | 948 | 331 | 414 | 121 | 82 | 12,454 |
| Validation | 217 | 79 | 92 | 25 | 21 | 2,773 |
| Held-out test | 292 | 103 | 127 | 36 | 26 | 3,756 |
| **Total** | **1,457** | **513** | **633** | **182** | **129** | **18,983** |

The test partition is official Fold 0 (292 images). The 1,165 Fold-0 trainval images were further divided into 948 training and 217 validation images using group-stratified splitting. The notebook also computes dHash visual groups over all images. The exported package does not contain per-image split membership needed to independently prove that no near-duplicate group crosses the official trainval/test boundary.

**Label compatibility warning:** the dataset card defines its `level` field as Hayashi severity grades. The AcneDGNet paper says the ACNE04 and AcneSCU images were reviewed and regraded according to AGS for that study. These labels should not be assumed to be identical.

## 7. Experimental results

### 7.1 Project results

Metrics below were recalculated from the 292 image-level predictions and checked against the exported benchmark CSV.

| Model | Grade-IV recall | Grade-IV precision | Grade-IV F1 | Specificity | Overall accuracy | QWK |
|---|---:|---:|---:|---:|---:|---:|
| M0 · RGB Swin-S | 88.46% | 82.14% | 85.19% | 98.12% | 77.05% | 0.8524 |
| M5 · ConvNeXt-S | 84.62% | **88.00%** | **86.27%** | **98.87%** | **85.27%** | **0.9112** |
| M7 · RegNetY-032 | **96.15%** | 69.44% | 80.65% | 95.86% | 79.11% | 0.8765 |
| M8b · 7-model ensemble | 84.62% | 78.57% | 81.48% | 97.74% | 83.90% | 0.9034 |
| M9 · 8-model ensemble | 84.62% | 81.48% | 83.02% | 98.12% | 83.56% | 0.9003 |

![Recomputed confusion matrices](results/confusion_matrices_recomputed.png)

The full 11-configuration table, per-image probabilities, Grade-IV error audit, training histories and ensemble weights are stored in `results/`. Detailed discussion is in [Experimental Results](docs/EXPERIMENTAL_RESULTS.md).

### 7.2 Original AcneDGNet result on ACNE04

The AcneDGNet paper reports the following retrospective ACNE04 results in Table 3:

| Metric | Published AcneDGNet |
|---|---:|
| ACNE04 test images | 147 |
| Grade-IV recall | 70.0% |
| Grade-IV precision | 82.4% |
| Overall accuracy | 91.2% |

### 7.3 Cross-study comparison — what it suggests

- M7's Grade-IV recall is numerically 26.15 percentage points higher than the paper's reported ACNE04 Grade-IV recall.
- M5's Grade-IV recall is numerically 14.62 points higher, with 88.00% precision versus the paper's 82.4%.
- But the project's highest overall accuracy is 85.27%, below the paper's 91.2% ACNE04 accuracy.
- M7's high recall comes with 11 false positives; its precision is 69.44%.

**These arithmetic differences are not proof of superiority.** Our 292-image Fold-0 test uses Hayashi labels from the dataset card; the paper reports a 147-image ACNE04 test under AGS regrading. The data split and ground-truth process are different. A fair direct comparison requires label harmonization and evaluation on the same held-out images under the same annotation protocol.

### 7.4 What can be said today

The current evidence supports a narrower statement: **the proposed framework contains useful Grade-IV-focused design ideas and one configuration achieved high Grade-IV recall on this particular Fold-0 test split.** The best balanced model and highest-recall model are different. The model does not currently demonstrate universal superiority to AcneDGNet.

## 8. What is improved and what remains unproven

### Research-design improvements

1. Additional geometry/shading channels are explored alongside RGB rather than relying only on RGB appearance.
2. More diverse backbones are benchmarked, including hierarchical and pyramid Transformers and modern CNNs.
3. Multi-scale lesion cues are combined with image-level grading.
4. Ordinal supervision encodes the ordered nature of acne grades.
5. Grade-IV downgrade penalties and validation-only threshold calibration directly target severe-case false negatives.
6. Auxiliary lesion-count learning adds a second source of supervision.
7. Detailed per-image outputs make false positives and false negatives auditable.

### Empirical improvements in this snapshot

- M7 provides the highest observed Grade-IV recall (25/26).
- M5 provides the highest Grade-IV F1 and overall accuracy among the tested configurations.

### Still unproven

- Whether depth/shading improves results independently of changes in backbone, resolution and loss.
- Whether the custom large-lesion proxy corresponds to nodules/cysts clinically.
- Whether the model works on other populations, cameras, lighting conditions or external hospitals.
- Whether its apparent Grade-IV sensitivity advantage persists across all five folds and under AGS labels.
- Whether this method outperforms the original AcneDGNet in a direct, statistically supported experiment.

## 9. Run on Kaggle

1. Download `notebooks/ACNE_PROJECT.ipynb` or open it from the GitHub repository in Kaggle.
2. In Kaggle, attach the ACNE04 dataset as an input or enable Internet to load the Hugging Face dataset.
3. Set **Accelerator = GPU** and enable Internet if pretrained model weights/depth weights must be downloaded.
4. Run all cells in order. The first cell checks/install minimum versions of `timm`, `transformers`, `albumentations` and `datasets`, then verifies CUDA.
5. Review the data audit before training: 1,457 images, 18,983 boxes, correct grade column and Fold-0 membership.
6. Let each of the eight neural configurations train. The run may take substantial GPU time; larger 384-resolution models require more memory.
7. Review `final_test_benchmark_comparison.csv`, `per_image_test_predictions_detailed.csv` and `ARTIFACT_AUDIT.md` after export.

Kaggle notebook environment settings can change. The saved log from the supplied run shows PyTorch `2.11.0+cu130`, `timm 1.0.30`, Albumentations `2.0.8`, two Tesla T4 GPUs, and successful loading of Depth Anything V2 Small. However, the code sets `DEVICE = cuda:0`; it does not automatically distribute training across both T4 devices.

For the exact configuration and caveats, see [Reproducibility](docs/REPRODUCIBILITY.md).

## 10. Output artifacts

| File | Purpose |
|---|---|
| `results/experiment_config.json` | Saved run configuration |
| `results/acne04_split_audit.csv` | Class/split/box counts |
| `results/training_history_all_models.csv` | Epoch-level model histories |
| `results/M*_history.json` | Per-model epoch history |
| `results/final_test_benchmark_comparison.csv` | Exported benchmark metrics |
| `results/per_image_test_predictions_detailed.csv` | True labels, predictions and probabilities for every test image |
| `results/grade4_error_analysis.csv` | Grade-IV cases and Grade-IV false positives/negatives |
| `results/confusion_matrices_all_models.csv` | Confusion matrices and normalized values |
| `results/ensemble_weights_and_calibration.csv` | Ensemble weights, temperatures and Grade-IV multipliers |
| `results/recomputed_metrics_from_predictions.csv` | Independent metric reconstruction from per-image predictions |
| `results/grade_iv_tradeoff.png` | Reconstructed Grade-IV recall/precision/F1 comparison |
| `results/overall_metrics_comparison.png` | Accuracy/balanced accuracy/macro-F1 comparison |
| `results/confusion_matrices_recomputed.png` | Clean confusion matrices for M0/M5/M7 |
| `results/ARTIFACT_AUDIT.md` | Data/metric consistency notes |

Trained neural checkpoint files are **not** included in this handover package. The raw facial image dataset is also omitted.

## 11. Reproducibility and known issues

### Exported metrics vs notebook's saved display

The uploaded notebook contains an older embedded Cell 12 table whose values differ from the exported benchmark and row-level predictions. To avoid silently using the stale notebook output, this repository reconstructs metrics from `per_image_test_predictions_detailed.csv`. The recomputed Grade-IV recall, precision, F1 and accuracy agree with `final_test_benchmark_comparison.csv` within the rounded display precision. Re-run the final export from the exact checkpoints before a paper submission and preserve the run outputs together.

### Fold and duplicate limitations

The notebook computes dHash groups over all 1,457 images and uses group-aware stratification within trainval for validation. The provided repository snapshot does not contain the per-image fold and group mapping needed to independently certify no near-duplicate groups cross the official Fold-0 trainval/test boundary. A future release should export this mapping and a cross-boundary overlap audit.

### Checkpoints

Checkpoint weights were not present in the uploaded project package. Reproducing predictions requires rerunning training or obtaining the exact model weights. The included training histories do not substitute for checkpoint files.

## 12. Limitations, ethics, and responsible use

- The Grade-IV test set contains only 26 images; uncertainty is substantial.
- The source labels are Hayashi grades; original AcneDGNet's ACNE04 table reports AGS regraded labels.
- The model has not been validated on a multi-site external cohort or prospectively with dermatologists.
- The model's pseudo-depth and shading channels are appearance cues, not clinically verified 3D measurements.
- The custom large-lesion channel is based on bounding-box area, not a medical diagnosis of nodules/cysts.
- High sensitivity can create many false positives; M7 demonstrates this directly.
- Dataset images are facial data. Do not redistribute raw images or identifiable derivatives unless permitted by the dataset terms and applicable privacy/consent rules.
- The Layered-Labs dataset card restricts the dataset to academic/research use and says it is not intended for clinical deployment. Review the current terms before use.

**This model must not be used to diagnose, triage, or recommend treatment.** Any clinical research extension would require dermatologist-adjudicated labels, external prospective validation, governance review and appropriate regulatory assessment.

See [Model Card](docs/MODEL_CARD.md).

## 13. Roadmap for a stronger research paper

- [ ] Reconcile Hayashi labels with the AcneDGNet paper's AGS labels using qualified dermatologists.
- [ ] Run all five official folds with a fixed evaluation protocol.
- [ ] Export per-image fold membership, duplicate-group IDs and cross-split near-duplicate audit.
- [ ] Run controlled ablations: RGB only; RGB+depth; RGB+shading; no lesion head; no ordinal loss; no Grade-IV asymmetric term; no calibration; no ensemble.
- [ ] Implement the original-style four-category RPN detector for comedones, papules, pustules and nodules/cysts.
- [ ] Evaluate lesion detection using per-class AP, recall, and IoU-threshold metrics.
- [ ] Add external validation with different capture sources and populations.
- [ ] Pre-specify target sensitivity/specificity and Grade-IV operating point before test evaluation.
- [ ] Export model checkpoints with hashes and environment lock details.
- [ ] Conduct calibration, subgroup and failure-mode analysis before any clinical discussion.

## 14. References

1. Gao, N., Wang, J., Zhao, Z., et al. (2025). **Evaluation of an acne lesion detection and severity grading model for Chinese population in online and offline healthcare scenarios.** *Scientific Reports*, 15, 1119. [https://doi.org/10.1038/s41598-024-84670-z](https://doi.org/10.1038/s41598-024-84670-z)
2. Layered-Labs. **ACNE04 dataset card.** [https://huggingface.co/datasets/Layered-Labs/ACNE04](https://huggingface.co/datasets/Layered-Labs/ACNE04)
3. Wu, X., Wen, N., Liang, J., et al. (2019). **Joint acne image grading and counting via label distribution learning.** *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*. [CVF Open Access](https://openaccess.thecvf.com/content_ICCV_2019/html/Wu_Joint_Acne_Image_Grading_and_Counting_via_Label_Distribution_Learning_ICCV_2019_paper.html)
4. Yang, L., Kang, B., Huang, Z., et al. (2024). **Depth Anything V2.** *Advances in Neural Information Processing Systems*. [Project page](https://depth-anything-v2.github.io/) · [Hugging Face model documentation](https://huggingface.co/docs/transformers/main/model_doc/depth_anything_v2)
5. Liu, Z., Lin, Y., Cao, Y., et al. (2021). **Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.** [arXiv](https://arxiv.org/abs/2103.14030)
6. Lin, T.-Y., Dollár, P., Girshick, R., et al. (2017). **Feature Pyramid Networks for Object Detection.** [arXiv](https://arxiv.org/abs/1612.03144)

## License and dataset terms

No project-specific open-source license was supplied with the uploaded materials. Unless a license is added by the project owner, do not assume that this repository's code is licensed for reuse. The ACNE04 dataset has its own academic/research-use terms; those terms do not automatically grant rights to redistribute raw images, annotations, or derived artifacts. The package deliberately excludes source facial images.
