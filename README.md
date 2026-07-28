# Post-Hurricane Building Damage Assessment
## EfficientNetB0 + CBAM Transfer Learning with Grad-CAM & Score-CAM Explainability

## Overview

This project presents a deep learning pipeline for **automated post-hurricane
building damage assessment** from satellite imagery. Given an aerial image of
a neighbourhood, the model classifies it as **damaged** or **undamaged** and
produces spatial attention heatmaps showing exactly which regions of the image
drove the prediction.

The system was developed and evaluated on the Hurricane Harvey satellite
dataset — 23,000 NOAA aerial images captured over Greater Houston, Texas
after Hurricane Harvey (August 2017).

> **Research motivation:** Manual inspection of post-disaster aerial imagery
> is slow, labour-intensive, and impractical at scale. A model that processes
> 23,000 images in ~40 minutes instead of days enables emergency response
> teams to prioritise resource allocation faster and more accurately.

---

## Key Results

| Metric           | Balanced Test | Imbalanced Test (8:1) | Drop     |
| Accuracy         | 93.95%        | 93.49%                | −0.46 pp |
| AUC-ROC          | 0.9872        | 0.9837                | −0.0035  |
| F1-Score         | 0.9399        | 0.7592                | −0.1807  |
| Damage Recall    | 93%           | 94%                   | —        |
| Damage Precision | 95%           | 99%                   | —        |  

**Computational profile:**
- Total parameters: 4,808,838
- Training time: 23.0 minutes (T4 GPU, Google Colab)
- Inference: 104.62 ms/image → 9.6 images/second
- 23,000 images processed in ~40.1 minutes

---

## Architecture
Input Satellite Image (128×128×3, raw pixels [0–255])
↓
EfficientNetB0 Backbone (ImageNet pretrained)
Phase 1: all 237 layers frozen — head only trained
Phase 2: top 50 layers unfrozen — fine-tuned at 1e-5
↓
CBAM Attention Module
Channel Attention: which of 1280 feature channels matter?
Spatial Attention: which of 4×4 spatial locations matter?
↓
Global Average Pooling → (1280-d vector)
BatchNormalization
Dense(256, GELU) → Dropout(0.4) → Dense(64, GELU)
↓
Dense(1, Sigmoid) → Damage Probability [0, 1]
↓
Explainability
Grad-CAM (gradient-based spatial heatmap)
Score-CAM (gradient-free spatial heatmap)

---

## What Makes This Different

Most published work on this dataset trains a classifier and reports accuracy
on the balanced test set. This project adds three things that existing
literature on this specific dataset does not include:

1. **CBAM attention module** between the EfficientNetB0 backbone and
   classification head — channel and spatial attention recalibration
   specifically motivated by the small spatial footprint of damaged
   structures in aerial imagery

2. **Cross-distribution evaluation** on the imbalanced `test_another`
   partition (8,000 damage: 1,000 no_damage) — quantifying the
   0.46 pp accuracy drop and 0.0035 AUC drop under realistic
   post-hurricane deployment conditions

3. **Dual explainability** using both Grad-CAM (gradient-based) and
   Score-CAM (gradient-free) — cross-method agreement validates that
   spatial attention is genuine and not a methodological artefact

---

## Dataset

**Hurricane Harvey Satellite Imagery** — compiled by Cao and Choe (2018)
from NOAA aerial photography.

| Split              | Damage | No Damage | Purpose                          |
| train_another      | 5,000  | 5,000     | Training                         |
| validation_another | 1,000  | 1,000     | Validation                       |
| test               | 1,000  | 1,000     | Balanced evaluation              |
| test_another       | 8,000  | 1,000     | Imbalanced deployment simulation |

Download via KaggleHub:
```python
import kagglehub
path = kagglehub.dataset_download(
    "kmader/satellite-images-of-hurricane-damage"
)
```

---
---

## Pipeline — 7 Steps

Following the panel-suggested architecture:

**Step 1 — Image Preprocessing and Augmentation**
- Resize to 128×128
- EfficientNetB0 internal normalisation (raw pixels [0–255] passed directly)
- Random horizontal + vertical flip
- Random rotation ±20°
- Random brightness [0.8, 1.2]
- Random contrast [0.8, 1.2] via custom preprocessing function
- Random zoom 10%
- Automatic class balance detection and weight computation

**Step 2 — EfficientNetB0 Transfer Learning**
- Phase 1: load ImageNet weights, freeze all 237 layers, train custom head
  for 5 epochs at η = 1×10⁻⁴
- Phase 2: unfreeze top 50 layers, fine-tune for 10 epochs at η = 1×10⁻⁵

**Step 3 — CBAM Attention Module**
- Channel attention with shared MLP (reduction ratio r=8)
- Spatial attention with 7×7 convolution
- Operates on 4×4×1280 EfficientNetB0 output

**Step 4 — Global Feature Aggregation**
- GlobalAveragePooling2D → 1280-d vector
- BatchNormalization
- Dense(256, GELU) → Dropout(0.4) → Dense(64, GELU)

**Step 5 — Binary Classification**
- Dense(1, Sigmoid) → damage probability
- Threshold 0.5 for default classification

**Step 6 — Explainability**
- Grad-CAM: gradient of predicted class w.r.t. last conv layer outputs
- Score-CAM: confidence-weighted activation map masking (top 50 channels)
- Side-by-side comparison figure for cross-method validation

**Step 7 — Performance Evaluation**
- Accuracy, Precision, Recall, F1-Score, AUC-ROC
- Inference time and parameter count
- Training time per phase

---

## Training Callbacks

Three automatic training helpers used throughout:

| Callback          | Monitors | Action                                   |
| ModelCheckpoint   | val_auc  | Saves model when AUC improves            |
| EarlyStopping     | val_auc  | Stops if no improvement for 5 epochs     |
| ReduceLROnPlateau | val_loss | Halves LR if no improvement for 3 epochs |

---


## Explainability Methods

### Grad-CAM
Computes the gradient of the predicted class score with respect to the final
convolutional layer's feature maps. Gradients are global-average-pooled to
obtain per-channel importance weights, which are used to produce a weighted
spatial heatmap. Requires no retraining. Implemented using TensorFlow
GradientTape — no third-party library dependencies.

### Score-CAM
Gradient-free alternative. For each of the top 50 most active channels in
the final convolutional layer, the activation map is upsampled to 128×128
and used as a soft mask on the input image. The model's confidence on the
masked image is the channel's importance score. The final heatmap is the
confidence-weighted sum of activation maps. More stable than Grad-CAM on
small 4×4 feature maps because it does not depend on gradient computation.

---


## Acknowledgements

Dataset collected by the National Oceanic and Atmospheric Administration
(NOAA) and compiled by Cao and Choe (2018). 
Training infrastructure provided by Google Colab.

---

## Author

**Khushi Hirawat**
Department of Information Technology
Indira Gandhi Delhi Technical University for Women, Delhi, India

---
