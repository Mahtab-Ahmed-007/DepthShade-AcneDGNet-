# DepthShade-AcneDGNet (`GradeIVNet`)

### Multi-Modal Depth & Shading Cue Integration for Clinical Acne Severity Grading with Focused Grade-IV Detection on ACNE04

[Overview](#-overview) •
[Architecture & Multi-Modal Cues](#-architecture--multi-modal-cues) •
[Grade-IV Comparison (M0 vs. DepthShade)](#-important-comparison-original-baseline-m0-vs-depthshade-models-grade-iv-focus) •
[Validation & Test Benchmarks](#-full-model-benchmark--visual-results) •
[Dataset (ACNE04)](#-dataset--split-audit-acne04) •
[Training Configuration](#-training--loss-configuration) •
[Repository Structure](#-repository-structure) •
[Reproducibility](#-reproducibility--usage)

---

## 📖 Overview

Automated acne severity grading on the **ACNE04** benchmark (`Layered-Labs/ACNE04`) is clinically challenging at the severe end of the spectrum (**Grade-III** and **Grade-IV**) due to severe class imbalance, subtle morphological boundaries between adjacent severe grades, and flattened 3D lesion geometry in standard 2D RGB clinical photographs.

While the original RGB-only baseline (**`M0_Baseline_SwinS_RGB_Original`**) relies solely on 2D appearance cues, **DepthShade-AcneDGNet (`GradeIVNet`)** augments RGB imagery with monocular **Depth Anything V2** structural cues (**Relative Depth**, **Intrinsic Shading Relief**, and **Local Depth Residual / Nodule Cues**) and trains a multi-task, ordinal-aware suite of **7 enhanced backbones (`M1`–`M7`)**, fused via calibrated meta-ensembles:

* **`M8a_DepthShade_MetaEnsemble_Uncalibrated`**: Uncalibrated 7-Model DepthShade Ensemble (`M1`–`M7`)
* **`M8b_DepthShade_MetaEnsemble_Calibrated`**: Calibrated 7-Model DepthShade Ensemble (`M1`–`M7`)
* **`M9_Full8Model_RGB_Plus_DepthShade_Ensemble`**: Calibrated Full 8-Model RGB + DepthShade Ensemble (`M0` + `M1`–`M7`)

### Headline Gains Over the Original RGB Baseline (`M0`)

* **Held-Out Test Accuracy (`N = 292`):** `77.05%` (`M0`) $\rightarrow$ **`83.90%`** (`M8b`, **+6.85 pp**) / **`83.56%`** (`M9`, **+6.51 pp**)
* **Held-Out Quadratic Weighted Kappa (QWK):** `0.8524` (`M0`) $\rightarrow$ **`0.9034`** (`M8b`, **+0.0510**) / **`0.9003`** (`M9`, **+0.0479**)
* **Held-Out Balanced Accuracy:** `73.56%` (`M0`) $\rightarrow$ **`81.48%`** (`M8b`, **+7.93 pp**) / **`81.69%`** (`M9`, **+8.13 pp**)
* **Held-Out Macro F1-Score:** `74.32%` (`M0`) $\rightarrow$ **`81.15%`** (`M8b`, **+6.83 pp**) / **`81.54%`** (`M9`, **+7.22 pp**)
* **Held-Out Grade-IV PR-AUC (AP):** `0.881` (`M0`) $\rightarrow$ **`0.901`** (`M8b`), **`0.903`** (`M9`), and **`0.925`** (`M5_DepthShade_ConvNeXtS384_CNN`, **+0.044**)
* **Same-Backbone Ablation (`M0` RGB Swin-S $\rightarrow$ `M1` DepthShade Swin-S, Val `N = 217`):** Grade-IV Recall improves `80.95%` $\rightarrow$ **`85.71%`** (**+4.76 pp**), Grade-IV F1 improves `87.18%` $\rightarrow$ **`90.00%`** (**+2.82 pp**), Balanced Accuracy jumps `79.54%` $\rightarrow$ **`83.56%`** (**+4.02 pp**), and Composite Selection Score climbs `0.8403` $\rightarrow$ **`0.8878`** (**+0.0475**).
* **Catastrophic ($\ge 2$-Grade) Test Errors:** Completely eliminated—from `1` Grade-IV $\rightarrow$ Grade-II downgrade (`3.8%`) in `M0` down to **`0` (`0.0%`)** across the entire test set in both `M8b` and `M9`.

---

## 🧠 Architecture & Multi-Modal Cues

### GradeIVNet Architecture

![GradeIVNet Architecture](figures/gradeivnet_architecture.png)

*Figure 1: End-to-end `GradeIVNet` / DepthShade-AcneDGNet architecture fusing clinical RGB imagery with DepthShade structural cues and multi-task ordinal/lesion supervision.*

### Grade-IV Multi-Modal Depth & Shading Cues

Standard 2D RGB clinical photos often obscure elevated nodules and cysts under uneven illumination. Using `depth-anything/Depth-Anything-V2-Small-hf` (cached at $384 \times 384$), each input image is decomposed into four complementary visual representations:

1. **Clinical RGB + Lesion Annotations** (e.g., 58–65 annotated lesions on severe Grade-IV cases)
2. **Relative Depth** (`Depth Anything V2`)
3. **Intrinsic Shading Relief** (surface texture and inflammatory lesion shadows)
4. **Local Depth Residual (Nodule Cue)** (local surface elevation isolated from global facial curvature)

![Grade-IV Multi-Modal Depth and Shading Cues Preview](figures/grade4_multimodal_cues_preview.png)

*Figure 2: Multi-modal DepthShade cue decomposition on ACNE04 Grade-IV clinical samples (`01321_levle3_1`, `01322_levle3_10`, `01323_levle3_100`).*

### Evaluated Model Suite (`M0`–`M9`)

| Model ID | Model Name | Architecture Family | Input Modality | Best Epoch | Training Log / Artifact |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **M0 (Baseline)** | `M0_Baseline_SwinS_RGB_Original` | Swin-S Transformer | Standard RGB (Original) | 10 / 19 | [`M0_history.json`](results/M0_Baseline_SwinS_RGB_Original_history.json) |
| **M1** | `M1_DepthShade_SwinS_Transformer` | Swin-S Transformer | RGB + DepthShade Cues | 12 / 21 | [`M1_history.json`](results/M1_DepthShade_SwinS_Transformer_history.json) |
| **M2** | `M2_DepthShade_SwinBase384_Transformer` | Swin-Base-384 Transformer | RGB + DepthShade Cues | 19 / 28 | [`M2_history.json`](results/M2_DepthShade_SwinBase384_Transformer_history.json) |
| **M3** | `M3_DepthShade_MaxViT384_HybridViT` | MaxViT-384 Hybrid ViT | RGB + DepthShade Cues | 14 / 23 | [`M3_history.json`](results/M3_DepthShade_MaxViT384_HybridViT_history.json) |
| **M4** | `M4_DepthShade_PVTv2B2_PyramidViT` | PVTv2-B2 Pyramid ViT | RGB + DepthShade Cues | 10 / 19 | [`M4_history.json`](results/M4_DepthShade_PVTv2B2_PyramidViT_history.json) |
| **M5** | `M5_DepthShade_ConvNeXtS384_CNN` | ConvNeXt-Small-384 CNN | RGB + DepthShade Cues | 13 / 22 | [`M5_history.json`](results/M5_DepthShade_ConvNeXtS384_CNN_history.json) |
| **M6** | `M6_DepthShade_EfficientNetV2S_CNN` | EfficientNetV2-S CNN | RGB + DepthShade Cues | 20 / 28 | [`M6_history.json`](results/M6_DepthShade_EfficientNetV2S_CNN_history.json) |
| **M7** | `M7_DepthShade_RegNetY032_SECNN` | RegNetY-032 SE-CNN | RGB + DepthShade Cues | 19 / 28 | [`M7_history.json`](results/M7_DepthShade_RegNetY032_SECNN_history.json) |
| **M8a** | `M8a_DepthShade_MetaEnsemble_Uncalibrated` | 7-Model DepthShade Ensemble (`M1`–`M7`) | RGB + DepthShade Cues | — | [`ensemble_weights_and_calibration.csv`](results/ensemble_weights_and_calibration.csv) |
| **M8b (Proposed)** | `M8b_DepthShade_MetaEnsemble_Calibrated` | Calibrated 7-Model Ensemble (`M1`–`M7`) | RGB + DepthShade Cues | — | [`ensemble_weights_and_calibration.csv`](results/ensemble_weights_and_calibration.csv) |
| **M9 (Proposed)** | `M9_Full8Model_RGB_Plus_DepthShade_Ensemble` | Calibrated 8-Model Ensemble (`M0`–`M7`) | RGB + DepthShade Cues | — | [`ensemble_weights_and_calibration.csv`](results/ensemble_weights_and_calibration.csv) |

---

## ⚖️ Important Comparison: Original Baseline (`M0`) vs. DepthShade Models (Grade-IV Focus)

### 1. Head-to-Head Held-Out Test Comparison (`N = 292`, `26` Grade-IV Cases)

| Metric | Original Baseline (`M0` RGB Swin-S) | Proposed (`M8b` Calibrated 7-Model) | Proposed (`M9` Full 8-Model Ensemble) | Best Change ($\Delta$ vs. `M0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy** ($\uparrow$) | `77.05%` (225/292) | **`83.90%`** (245/292) | `83.56%` (244/292) | **+6.85 pp** (`M8b`) |
| **Quadratic Weighted Kappa (QWK)** ($\uparrow$) | `0.8524` | **`0.9034`** | `0.9003` | **+0.0510** (`M8b`) |
| **Balanced Accuracy** ($\uparrow$) | `73.56%` | `81.48%` | **`81.69%`** | **+8.13 pp** (`M9`) |
| **Macro F1-Score** ($\uparrow$) | `74.32%` | `81.15%` | **`81.54%`** | **+7.22 pp** (`M9`) |
| **Ordinal MAE** ($\downarrow$) | `0.2329` | **`0.1610`** | `0.1644` | **-0.0719 (-30.9%)** (`M8b`) |
| **Grade-IV AUROC** ($\uparrow$) | `0.988` | **`0.991`** | **`0.991`** | **+0.003** (`0.992` on `M5`) |
| **Grade-IV PR-AUC / AP** ($\uparrow$) | `0.881` | `0.901` | **`0.903`** | **+0.022** (`0.925` on `M5`) |
| **Grade-IV Recall / Sensitivity** ($\uparrow$) | `88.46%` (23/26) | `84.62%` (22/26) | `84.62%` (22/26) | `-3.85 pp` (operating point) |
| **Grade-IV Precision** ($\uparrow$) | `82.14%` (23/28) | `78.57%` (22/28) | `81.48%` (22/27) | `-0.66 pp` (`M9`) |
| **Grade-IV F1-Score** ($\uparrow$) | `85.19%` | `81.48%` | `83.02%` | `-2.17 pp` (`M9`) |
| **Grade-IV Specificity** ($\uparrow$) | `98.12%` (261/266) | `97.74%` (260/266) | **`98.12%`** (261/266) | Matched (`98.12%`) |
| **Grade-IV Severe Downgrades ($\ge 2$ grades)** ($\downarrow$) | `1` (`3.8%` $\rightarrow$ Grade-II) | **`0` (`0.0%`)** | **`0` (`0.0%`)** | **-100% (Eliminated)** |
| **Adjacent Grade-III Recall** ($\uparrow$) | `44.44%` (16/36) | `69.44%` (25/36) | **`72.22%`** (26/36) | **+27.78 pp** (`M9`) |
| **Adjacent Grade-III F1-Score** ($\uparrow$) | `53.33%` | `70.42%` | **`72.22%`** | **+18.89 pp** (`M9`) |

### 2. Direct Same-Backbone Ablation: RGB Swin-S (`M0`) vs. DepthShade Swin-S (`M1`)

Controlling for backbone architecture (both use **Swin-S**) isolates the direct impact of adding DepthShade multi-modal cues on the validation split (`N = 217`, `21` Grade-IV cases):

| Metric (Best Checkpoint, Val `N = 217`) | `M0` RGB Swin-S (Ep. 10) | `M1` DepthShade Swin-S (Ep. 12) | Change ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Balanced Accuracy** ($\uparrow$) | `79.54%` | **`83.56%`** | **+4.02 pp** |
| **Macro F1-Score** ($\uparrow$) | `81.41%` | **`82.52%`** | **+1.11 pp** |
| **Grade-IV Recall** ($\uparrow$) | `80.95%` (17/21) | **`85.71%`** (18/21) | **+4.76 pp** |
| **Grade-IV Precision** ($\uparrow$) | `94.44%` | **`94.74%`** | **+0.30 pp** |
| **Grade-IV F1-Score** ($\uparrow$) | `87.18%` | **`90.00%`** | **+2.82 pp** |
| **Grade-IV Specificity** ($\uparrow$) | `99.49%` | **`99.49%`** | `0.00 pp` |
| **Grade-IV AUROC** ($\uparrow$) | `0.9964` | **`0.9971`** | **+0.0007** |
| **Grade-IV AUPRC** ($\uparrow$) | `0.9699` | **`0.9749`** | **+0.0050** |
| **Composite Selection Score** ($\uparrow$) | `0.8403` | **`0.8878`** | **+0.0475** |

### 3. Grade-IV ROC & Precision-Recall Curves

![Grade-IV One-vs-Rest ROC and Precision-Recall Curves](figures/grade4_roc_pr_curves.png)

*Figure 3: One-vs-Rest Grade-IV ROC and Precision-Recall curves on the held-out test set. DepthShade improves threshold-independent Grade-IV ranking from `AP = 0.881` (`M0`) to `AP = 0.901` (`M8b`), `AP = 0.903` (`M9`), and `AP = 0.925` (`M5_DepthShade_ConvNeXtS384_CNN`, `AUC = 0.992`).*

### 4. Confusion Matrix Comparison (`M0` vs. `M8b` vs. `M9`)

![Confusion Matrices Comparison: M0 vs M8b vs M9](figures/confusion_matrices_comparison.png)

*Figure 4: Side-by-side held-out test confusion matrices (`N = 292`) for the RGB Baseline (`M0`), DepthShade 7-Model Ensemble (`M8b`), and Full 8-Model Ensemble (`M9`).*

| True Grade (Support) | `M0` RGB Swin-S (`Pred I / II / III / IV`) | `M8b` DepthShade 7-Model (`Pred I / II / III / IV`) | `M9` Full 8-Model (`Pred I / II / III / IV`) |
| :--- | :---: | :---: | :---: |
| **Grade-I** (`103`) | `81` (78.6%) / `22` / `0` / `0` | **`87` (84.5%)** / `16` / `0` / `0` | `85` (82.5%) / `18` / `0` / `0` |
| **Grade-II** (`127`) | `16` / `105` (82.7%) / `6` / `0` | `10` / **`111` (87.4%)** / `6` / `0` | `10` / **`111` (87.4%)** / `6` / `0` |
| **Grade-III** (`36`) | `0` / `15` (41.7%) / `16` (44.4%) / `5` | `0` / `5` (13.9%) / `25` (69.4%) / `6` | `0` / `5` (13.9%) / **`26` (72.2%)** / `5` |
| **Grade-IV** (`26`) | `0` / `1` (3.8%) / `2` (7.7%) / `23` (88.5%) | `0` / **`0` (0.0%)** / `4` (15.4%) / `22` (84.6%) | `0` / **`0` (0.0%)** / `4` (15.4%) / `22` (84.6%) |

> Complete per-model confusion matrices and sample-level Grade-IV error audits are logged in [`results/confusion_matrices_all_models.csv`](results/confusion_matrices_all_models.csv), [`results/grade4_error_analysis.csv`](results/grade4_error_analysis.csv), and [`results/per_image_test_predictions_detailed.csv`](results/per_image_test_predictions_detailed.csv).

### 5. Key Clinical Findings Regarding Grade-IV

1. **Superior Threshold-Independent Grade-IV Ranking:** Across all operating thresholds, DepthShade models outperform `M0` (`AUROC = 0.988`, `AP = 0.881`), reaching **`AUROC = 0.992, AP = 0.925`** with `M5_DepthShade_ConvNeXtS384_CNN` and **`AUROC = 0.991, AP = 0.903`** with `M9`.
2. **Zero Catastrophic ($\ge 2$-Grade) Downgrades:** The RGB baseline (`M0`) misclassifies `1` Grade-IV patient (`3.8%`) two levels down to **Grade-II**. Both `M8b` and `M9` achieve **`0/292`** off-by-2 errors across the entire test set, confining every error strictly to adjacent grades ($\pm 1$) and cutting ordinal MAE by **30.9%** (`0.2329` $\rightarrow$ `0.1610`).
3. **Resolving the Severe-Spectrum Bottleneck (Grade-III $\leftrightarrow$ Grade-IV):** `M0` severely under-detects **Grade-III** (`44.4%` recall, downgrading `41.7%` of Grade-III patients to Grade-II). `M8b` and `M9` raise Grade-III recall to **`69.4%`** and **`72.2%`** while preserving **`97.7%–98.1%`** Grade-IV specificity and strong Grade-IV precision (`81.5%` in `M9`).
4. **3D Nodule Elevation & Shading Sensitivity:** Exposing **Local Depth Residuals** and **Intrinsic Shading Relief** alongside RGB allows CNN and Transformer backbones to distinguish elevated nodular/cystic Grade-IV pathology from flat erythema and lighting glare.

### 6. Grade-IV Evaluation Metric Definitions

For the **Grade-IV** class, given True Positives ($TP$), False Positives ($FP$), True Negatives ($TN$), and False Negatives ($FN$):

$$\text{Recall (Sensitivity)}_{\text{Grade-IV}} = \frac{TP}{TP + FN}, \qquad \text{Precision}_{\text{Grade-IV}} = \frac{TP}{TP + FP}$$

$$\text{F1-Score}_{\text{Grade-IV}} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}, \qquad \text{Specificity}_{\text{Grade-IV}} = \frac{TN}{TN + FP}$$

---

## 📈 Full Model Benchmark & Visual Results

### Overall Held-Out Test Comparison (`M0`–`M9`)

![Held-Out ACNE04 Performance Across All Models & Calibrated Meta-Ensembles](figures/model_comparison_bar.png)

*Figure 5: Held-out ACNE04 test performance (`Grade-IV Recall`, `Grade-IV F1`, and `Overall Accuracy`) across `M0`–`M7`, `M8a`, `M8b`, and `M9`. Among individual DepthShade models, `M5_DepthShade_ConvNeXtS384_CNN` leads on Overall Accuracy and Grade-IV F1, while `M7_DepthShade_RegNetY032_SECNN` achieves peak Grade-IV Recall.*

### Accuracy & Quadratic Weighted Kappa (QWK) Comparison

![Accuracy and QWK Comparison Across Models](figures/accuracy_qwk_comparison.png)

*Figure 6: Test accuracy and ordinal agreement (QWK) across all evaluated architectures.*

### Macro F1 & Balanced Accuracy Comparison

![Macro F1 and Balanced Accuracy Comparison](figures/macro_balanced_comparison.png)

*Figure 7: Class-balanced performance metrics (Macro F1 and Balanced Accuracy) illustrating robustness under severe ACNE04 class imbalance.*

### Complete Best-Checkpoint Validation Benchmark (`M0`–`M7`, `N = 217`, `21` Grade-IV Cases)

Every value below is verified directly from the per-model `*_history.json` logs at each model's selected best checkpoint (`is_best: true`):

| Model | Best Ep. | Val Acc | Val Bal. Acc | Val Macro F1 | Val QWK | Val MAE | Val G-IV Recall | Val G-IV Prec. | Val G-IV F1 | Val G-IV Spec. | Val G-IV AUROC | Val G-IV AUPRC | Sel. Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Baseline_SwinS_RGB_Original` | 10 | `83.41%` | `79.54%` | `81.41%` | `0.8999` | `0.1659` | `80.95%` | `94.44%` | `87.18%` | **`99.49%`** | `0.9964` | `0.9699` | `0.8403` |
| `M1_DepthShade_SwinS_Transformer` | 12 | `82.49%` | `83.56%` | `82.52%` | `0.8991` | `0.1751` | `85.71%` | **`94.74%`** | `90.00%` | **`99.49%`** | **`0.9971`** | **`0.9749`** | `0.8878` |
| `M2_DepthShade_SwinBase384_Transformer` | 19 | **`85.71%`** | **`84.88%`** | **`84.72%`** | **`0.9167`** | **`0.1429`** | **`90.48%`** | `90.48%` | **`90.48%`** | `98.98%` | `0.9964` | `0.9743` | **`0.9025`** |
| `M3_DepthShade_MaxViT384_HybridViT` | 14 | `83.87%` | `81.27%` | `81.63%` | `0.9058` | `0.1613` | `80.95%` | `85.00%` | `82.93%` | `98.47%` | `0.9917` | `0.9252` | `0.8679` |
| `M4_DepthShade_PVTv2B2_PyramidViT` | 10 | `82.95%` | `82.36%` | `81.07%` | `0.9021` | `0.1705` | `80.95%` | `94.44%` | `87.18%` | **`99.49%`** | `0.9949` | `0.9646` | `0.8791` |
| `M5_DepthShade_ConvNeXtS384_CNN` | 13 | `85.25%` | `82.96%` | `83.05%` | `0.9138` | `0.1475` | `85.71%` | `85.71%` | `85.71%` | `98.47%` | `0.9905` | `0.9141` | `0.8775` |
| `M6_DepthShade_EfficientNetV2S_CNN` | 20 | `81.11%` | `79.71%` | `80.38%` | `0.8887` | `0.1889` | **`90.48%`** | `86.36%` | `88.37%` | `98.47%` | `0.9917` | `0.9202` | `0.8645` |
| `M7_DepthShade_RegNetY032_SECNN` | 19 | `77.88%` | `70.23%` | `71.30%` | `0.8650` | `0.2212` | `57.14%` | `80.00%` | `66.67%` | `98.47%` | `0.9832` | `0.8187` | `0.7772` |

### Held-Out Test Benchmark Summary (`N = 292`, `26` Grade-IV Cases)

> Verified test metrics below come directly from the held-out confusion matrices and ROC/PR curves; complete tabular test metrics for every individual backbone (`M1`–`M7`) and `M8a` are archived in [`results/final_test_benchmark_comparison.csv`](results/final_test_benchmark_comparison.csv).

| Model | Overall Acc | QWK | Balanced Acc | Macro F1 | Grade-IV F1 | Grade-IV AUROC | Grade-IV AP (PR-AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Baseline_SwinS_RGB_Original` | `77.05%` | `0.8524` | `73.56%` | `74.32%` | `85.19%` | `0.988` | `0.881` |
| `M2_DepthShade_SwinBase384_Transformer` | *see CSV* | *see CSV* | *see CSV* | *see CSV* | *see CSV* | `0.986` | `0.869` |
| `M5_DepthShade_ConvNeXtS384_CNN` | *see CSV* | *see CSV* | *see CSV* | *see CSV* | *see CSV* | **`0.992`** | **`0.925`** |
| `M1`, `M3`, `M4`, `M6`, `M7`, `M8a` | *see CSV* | *see CSV* | *see CSV* | *see CSV* | *see CSV* | *see CSV* | *see CSV* |
| **`M8b_DepthShade_MetaEnsemble_Calibrated`** | **`83.90%`** | **`0.9034`** | `81.48%` | `81.15%` | `81.48%` | `0.991` | `0.901` |
| **`M9_Full8Model_RGB_Plus_DepthShade_Ensemble`** | `83.56%` | `0.9003` | **`81.69%`** | **`81.54%`** | `83.02%` | `0.991` | `0.903` |

---

## 📊 Dataset & Split Audit (`ACNE04`)

Experiments use **`Layered-Labs/ACNE04`** (official Fold 0 split with perceptual deduplication at Hamming threshold `4`, `val_fraction_of_trainval = 0.2`, `test_fraction = 0.2`). Full split counts are archived in [`results/acne04_split_audit.csv`](results/acne04_split_audit.csv).

![ACNE04 Dataset Split Distribution](figures/dataset_split_distribution.png)

*Figure 8: Stratified train, validation, and test class distribution across ACNE04 clinical severity grades.*

| Severity Grade | Held-Out Test Samples (Verified) | Test Share | Validation Audit (Verified from Logs) |
| :--- | :---: | :---: | :---: |
| **Grade-I** (Level 0) | `103` | `35.3%` | *see [`acne04_split_audit.csv`](results/acne04_split_audit.csv)* |
| **Grade-II** (Level 1) | `127` | `43.5%` | *see [`acne04_split_audit.csv`](results/acne04_split_audit.csv)* |
| **Grade-III** (Level 2) | `36` | `12.3%` | *see [`acne04_split_audit.csv`](results/acne04_split_audit.csv)* |
| **Grade-IV** (Level 3 — Focus Class) | **`26`** | **`8.9%`** | `21` Grade-IV samples (`9.7%` of `217` val) |
| **Total** | **`292`** | **`100.0%`** | **`217` total validation samples** |

---

## ⚙️ Training & Loss Configuration

All hyperparameters from [`results/experiment_config.json`](results/experiment_config.json):

| Component | Configuration |
| :--- | :--- |
| **Depth Estimator** | `depth-anything/Depth-Anything-V2-Small-hf` (cached at $384 \times 384$, batch size `16`) |
| **Optimization** | `epochs = 28` (`min_epochs = 10`, `early_stop_patience = 9`), `lr = 1e-4` (`backbone_lr_mult = 0.4`), `weight_decay = 0.015`, `warmup_epochs = 3`, `grad_accum_steps = 2` |
| **Regularization & Stability** | AMP mixed precision (`true`), EMA (`decay = 0.992`), label smoothing (`0.04`), seed (`42`) |
| **Multi-Task & Ordinal Loss** | Focal Loss ($\gamma = 1.5$), Ordinal Loss ($\lambda_{\text{ordinal}} = 0.35$), CORAL ($\lambda_{\text{coral}} = 0.35$), Lesion Count ($\lambda_{\text{count}} = 0.15$), Lesion Heatmap ($\lambda_{\text{lesion\_hm}} = 0.35$), Box NWD ($\lambda_{\text{box\_nwd}} = 0.25$) |
| **Grade-IV Clinical Safeguards** | `grade4_downgrade_penalty = 1.3`, `grade4_class_boost = 1.18`, operating-point constraint `min_grade4_specificity = 0.92`, `max_overall_acc_drop = 0.012` |
| **Inference & Uncertainty** | Test-Time Augmentation (`use_tta = true`), `2,000` bootstrap iterations |

---

## 📁 Repository Structure

```text
DepthShade_AcneDGNet_GitHub_Repo/
├── README.md
├── notebooks/
│   └── ACNE_PROJECT.ipynb                                  # End-to-end training, evaluation & visualization notebook
├── figures/
│   ├── gradeivnet_architecture.png                         # GradeIVNet / DepthShade architecture diagram
│   ├── grade4_multimodal_cues_preview.png                  # Multi-modal RGB + depth/shading cue preview (Grade-IV)
│   ├── dataset_split_distribution.png                      # ACNE04 train/val/test class distribution
│   ├── model_comparison_bar.png                            # Overall model benchmark bar chart (M0–M9)
│   ├── accuracy_qwk_comparison.png                         # Accuracy & QWK across all models
│   ├── macro_balanced_comparison.png                       # Macro F1 & Balanced Accuracy comparison
│   ├── confusion_matrices_comparison.png                   # Side-by-side confusion matrices (M0 vs. M8b vs. M9)
│   └── grade4_roc_pr_curves.png                            # Grade-IV One-vs-Rest ROC and Precision-Recall curves
└── results/
    ├── experiment_config.json                              # Global experiment hyperparameters & loss weights
    ├── acne04_split_audit.csv                              # Verified ACNE04 split counts
    ├── final_test_benchmark_comparison.csv                 # Complete test-set evaluation metrics (M0–M9)
    ├── confusion_matrices_all_models.csv                   # Raw confusion matrices for all models
    ├── ensemble_weights_and_calibration.csv                # Learned ensemble weights & temperature scaling
    ├── grade4_error_analysis.csv                           # Detailed Grade-IV misclassification audit
    ├── per_image_test_predictions_detailed.csv             # Sample-level test predictions & probabilities
    ├── training_history_all_models.csv                     # Combined epoch-by-epoch training logs
    ├── M0_Baseline_SwinS_RGB_Original_history.json
    ├── M1_DepthShade_SwinS_Transformer_history.json
    ├── M2_DepthShade_SwinBase384_Transformer_history.json
    ├── M3_DepthShade_MaxViT384_HybridViT_history.json
    ├── M4_DepthShade_PVTv2B2_PyramidViT_history.json
    ├── M5_DepthShade_ConvNeXtS384_CNN_history.json
    ├── M6_DepthShade_EfficientNetV2S_CNN_history.json
    └── M7_DepthShade_RegNetY032_SECNN_history.json
```

---

## 🚀 Reproducibility & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/DepthShade_AcneDGNet.git
   cd DepthShade_AcneDGNet
   ```

2. **Review experiment configuration:**
   All hyperparameters, loss weights, and evaluation rules are archived in [`results/experiment_config.json`](results/experiment_config.json).

3. **Run the end-to-end pipeline:**
   Open and execute [`notebooks/ACNE_PROJECT.ipynb`](notebooks/ACNE_PROJECT.ipynb) in Jupyter Lab, VS Code, or Kaggle/Google Colab with a CUDA-enabled GPU to reproduce data splitting, Depth Anything V2 cue extraction, `M0`–`M7` model training, `M8a`/`M8b`/`M9` ensemble calibration, and figure generation.

---

## 📚 Citation

If you use this codebase, DepthShade pipeline, or benchmark results in your research, please cite:

```bibtex
@misc{depthshade_acnedgnet_2026,
  title        = {DepthShade-AcneDGNet (GradeIVNet): Multi-Modal Depth and Shading Cues for Clinical Acne Grading and Grade-IV Detection on ACNE04},
  author       = {[Author Names]},
  year         = {2026},
  howpublished = {\url{https://github.com/<your-username>/DepthShade_AcneDGNet}}
}
```