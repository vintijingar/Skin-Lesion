# Skin Lesion Classification: Benchmarking Backbones with and without Clip+Attention

Summer internship project at the **Indian Institute of Technology Jodhpur**, supervised by **Dr. Pratik Mazumder** (Assistant Professor).
Author: **Vinti Jingar**, MBM University, Jodhpur. Duration: 1 June 2026 to 15 July 2026.

This repository studies multi-class skin lesion classification on dermoscopic images. It is built around the paper **TransXV2S-Net** (Saeed et al., *Knowledge-Based Systems*, vol. 337, 2026) and compares seven backbone networks, each with and without a **Clip+Attention** module, on the **ISIC 2019** and **HAM10000** datasets.


---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Motivation](#2-motivation)
3. [Datasets](#3-datasets)
4. [Preprocessing](#4-preprocessing)
5. [Models Benchmarked](#5-models-benchmarked)
6. [Experimental Setup](#6-experimental-setup)
7. [Results](#7-results)
8. [Key Findings](#8-key-findings)
9. [Comparison with the Reference Paper](#9-comparison-with-the-reference-paper)
10. [Repository Structure](#10-repository-structure)
11. [Installation](#11-installation)
12. [Usage](#12-usage)
13. [Reproducibility](#13-reproducibility)
14. [Limitations](#14-limitations)
15. [Future Work](#15-future-work)
16. [Acknowledgements](#17-acknowledgements)

---

## 1. Project Overview

Skin cancer is among the most common cancers worldwide, and early diagnosis greatly improves survival. Automated classification of dermoscopic images can support clinicians, but it is hard because the data are heavily imbalanced, image quality varies, and different lesion types can look alike.

The reference paper, **TransXV2S-Net**, reports 95.26% accuracy on ISIC 2019 and 95% on HAM10000 using a dual-branch hybrid model:

- an **EfficientNetV2S** backbone with a **Swin Transformer** block, and
- a modified **Xception** network with a **Dual-Contextual Graph Attention Network (DCGAN)**,
- trained on images preprocessed with hair removal and **Gray World Standard Deviation (GWSD)** normalisation.

This project has two parts:

1. **Paper study:** understanding the architecture, preprocessing, ablation results and limitations of TransXV2S-Net.
2. **Own experiments:** benchmarking seven standard backbones with the same preprocessing and seed, with and without a Clip+Attention module, and comparing accuracy, precision, recall, F1-score, parameter count and throughput.

## 2. Motivation

High overall accuracy can hide complete failure on rare classes. In the reference paper, the vascular lesion class (VASC) reached **0% recall** on the external HAM10000 test, and actinic keratosis (AKIEC) reached only **37% recall**. These failures come from extreme class imbalance and dataset shift, which are exactly the problems studied in **few-shot learning**, **zero-shot learning** and **incremental learning**, the research areas of the supervisor.

The experiments here ask a practical question: how much of the paper's accuracy can be recovered by a much lighter and faster model, and does an attention module help across different backbone families (CNNs and Transformers)?

## 3. Datasets

| Dataset | Use | Images | Classes |
|---|---|---|---|
| ISIC 2019 | Training and testing | 25,331 | 8 (NV, MEL, BCC, BKL, AKIEC, SCC, VASC, DF) |
| HAM10000 | Second benchmark / external validation | 10,015 | 7 |

Both datasets are strongly imbalanced. In ISIC 2019 the largest class (melanocytic nevi, 12,875 images) is about **53.9 times** larger than the smallest (dermatofibroma, 239 images). In HAM10000 the maximum imbalance ratio is about **58.3 to 1**.

**Where to get the data**

- ISIC 2019: https://challenge.isic-archive.com/data/ (ISIC Archive)
- HAM10000: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T

The datasets are not included in this repository. Please accept their licences and terms of use when downloading.


## 4. Preprocessing

All experiments use the same two-step preprocessing, following the reference paper:

1. **Hair removal:** Gaussian blur, Sobel edge detection, morphological refinement and neighbourhood inpainting remove hair artefacts that hide lesion details.
2. **GWSD (Gray World Standard Deviation) normalisation:** each colour channel is rescaled to a target mean and standard deviation, then clipped to the valid pixel range and centre-cropped. This standardises colour balance and contrast across images.

`[TODO: state the final input image size and any augmentation used.]`

## 5. Models Benchmarked

| Family | Backbone | Notes |
|---|---|---|
| CNN | EfficientNetV2S | Backbone also used in TransXV2S-Net |
| CNN | Xception | Second branch in TransXV2S-Net |
| CNN | DenseNet169 | |
| CNN | ResNet50 | |
| Transformer | Swin Transformer | Hierarchical, shifted-window attention |
| Transformer | DeiT | Data-efficient image Transformer |
| Transformer | ViT-S | Small Vision Transformer |

Each backbone is trained twice:

- **Baseline:** the plain backbone.
- **+ Clip+Attention:** the same backbone with the Clip+Attention module added. 

## 6. Experimental Setup

| Item | Value |
|---|---|
| Random seed | 42 |
| Preprocessing | Hair removal + GWSD |
| Metrics | Accuracy (Acc), Precision (Pre), Recall (Re), F1-score (F1) |
| Efficiency metrics | Parameters in millions (Param), throughput in images per second (Thr) |


The reference paper trains with categorical cross-entropy loss and the Adamax optimiser.


## 7. Results

All values are percentages except Param (millions) and Thr (images per second). The first row is the reference paper's TransXV2S-Net, shown for comparison.

### 7.1 ISIC 2019 (seed = 42, GWSD + hair removal)

| Approach | Acc | Pre | Re | F1 | Param (M) | Thr (img/s) |
|---|---|---|---|---|---|---|
| Paper: TransXV2S-Net | 95.26 | 94.47 | 94.30 | 94.32 | 60.69 | 142.96 |
| EfficientNetV2S | 87.49 | 80.66 | 82.53 | 81.34 | 20.18 | 1307.32 |
| EfficientNetV2S + Clip+Attention | **90.53** | 85.63 | 88.08 | 86.40 | 25.14 | 1411.91 |
| Swin Transformer | 85.00 | 79.64 | 78.54 | 78.94 | 48.84 | 409.83 |
| Swin Transformer + Clip+Attention | 83.84 | 81.24 | 73.59 | 76.78 | 50.34 | 412.80 |
| Xception | 87.43 | 79.99 | 83.04 | 81.22 | 20.82 | 2084.77 |
| Xception + Clip+Attention | 89.84 | 85.05 | 85.25 | 84.69 | 29.58 | 1941.91 |
| DenseNet169 | 82.59 | 75.39 | 75.61 | 75.34 | 12.49 | 1050.04 |
| DenseNet169 + Clip+Attention | 85.22 | 79.90 | 79.44 | 79.29 | 15.62 | 1128.33 |
| DeiT | 77.11 | 69.80 | 66.87 | 67.63 | 5.5 | 3981.68 |
| DeiT + Clip+Attention | 76.69 | 66.61 | 64.69 | 65.47 | 8.03 | 3434.31 |
| ResNet50 | 84.31 | 75.37 | 78.53 | 76.24 | 23.52 | 2187.31 |
| ResNet50 + Clip+Attention | 88.10 | 82.02 | 81.84 | 81.35 | 30.81 | 2149.74 |
| ViT-S | 78.49 | 70.24 | 64.77 | 66.94 | 21.61 | 2033.65 |
| ViT-S + Clip+Attention | 76.16 | 67.04 | 59.71 | 62.11 | 22.48 | 1972.87 |

### 7.2 HAM10000 (seed = 42, GWSD + hair removal)

| Approach | Acc | Pre | Re | F1 | Param (M) | Thr (img/s) |
|---|---|---|---|---|---|---|
| EfficientNetV2S | 87.62 | 85.98 | 78.95 | 81.96 | 20.18 | 1408.28 |
| EfficientNetV2S + Clip+Attention | **89.54** | 84.65 | 87.75 | 86.02 | 25.41 | 1252.53 |
| Swin Transformer | 83.43 | 73.59 | 67.71 | 68.89 | 48.84 | 410.62 |
| Swin Transformer + Clip+Attention | 85.33 | 76.93 | 79.37 | 77.86 | 50.34 | 412.17 |
| Xception | 86.33 | 77.21 | 76.50 | 76.20 | 20.82 | 2074.97 |
| Xception + Clip+Attention | 86.83 | 85.06 | 78.30 | 81.01 | 22.66 | 1973.11 |
| DenseNet169 | 85.63 | 78.80 | 75.31 | 76.53 | 12.49 | 1100.69 |
| DenseNet169 + Clip+Attention | 85.83 | 77.79 | 75.46 | 76.28 | 15.62 | 962.03 |
| DeiT | 81.24 | 66.27 | 63.64 | 64.15 | 21.61 | 2049.47 |
| DeiT + Clip+Attention | 79.34 | 64.97 | 67.69 | 66.04 | 22.48 | 1936.07 |
| ResNet50 | 85.83 | 83.52 | 75.37 | 78.40 | 23.52 | 2169.30 |
| ResNet50 + Clip+Attention | 85.13 | 76.14 | 78.77 | 77.15 | 25.36 | 2009.22 |
| ViT-S | 81.44 | 70.86 | 71.64 | 71.02 | 21.61 | 2039.33 |
| ViT-S + Clip+Attention | 80.44 | 65.40 | 64.62 | 64.53 | 22.48 | 1805.59 |

### 7.3 Change from adding Clip+Attention (percentage points)

| Backbone | ISIC 2019 ΔAcc | ISIC 2019 ΔF1 | HAM10000 ΔAcc | HAM10000 ΔF1 |
|---|---|---|---|---|
| EfficientNetV2S | +3.04 | +5.06 | +1.92 | +4.06 |
| Swin Transformer | −1.16 | −2.16 | +1.90 | +8.97 |
| Xception | +2.41 | +3.47 | +0.50 | +4.81 |
| DenseNet169 | +2.63 | +3.95 | +0.20 | −0.25 |
| DeiT | −0.42 | −2.16 | −1.90 | +1.89 |
| ResNet50 | +3.79 | +5.11 | −0.70 | −1.25 |
| ViT-S | −2.33 | −4.83 | −1.00 | −6.49 |

## 8. Key Findings

- **Best own model:** EfficientNetV2S with Clip+Attention was the best on both datasets, with 90.53% accuracy and 86.40% F1 on ISIC 2019, and 89.54% accuracy and 86.02% F1 on HAM10000.
- **CNNs benefit most:** on ISIC 2019, Clip+Attention improved all four CNN backbones (EfficientNetV2S, Xception, DenseNet169, ResNet50) by 2.41 to 3.79 points of accuracy.
- **Plain Transformers do not benefit:** Swin, DeiT and ViT-S lost accuracy on ISIC 2019. DeiT and ViT-S were also the weakest models overall, which is consistent with Transformers needing more data than these imbalanced datasets provide.
- **Less consistent on HAM10000:** the module helped EfficientNetV2S, Swin, Xception and DenseNet169, but reduced accuracy for DeiT, ResNet50 and ViT-S. A gain on one dataset does not always carry over to another.
- **Cost of the module:** Clip+Attention adds roughly 0.9 to 8.8 M parameters on ISIC 2019, with small and mixed changes in throughput.

## 9. Comparison with the Reference Paper

| | TransXV2S-Net (paper) | EfficientNetV2S + Clip+Attention (this work) |
|---|---|---|
| ISIC 2019 accuracy | 95.26% | 90.53% |
| ISIC 2019 F1 | 94.32% | 86.40% |
| Parameters | 60.69 M | 25.14 M |
| Throughput | 142.96 img/s | 1411.91 img/s |

My best model is about **4.7 points below** the paper in accuracy on ISIC 2019, but uses about **41% of the parameters** and runs about **10 times faster**. It is also about 0.8 points above the paper's own EfficientNetV2S baseline (89.72%). The comparison is indicative only, because the training setups and splits may differ from those in the paper.

## 10. Repository Structure

`[TODO: adjust this to match your actual repository.]`

```text
.
├── README.md
├── requirements.txt
├── data/                    # datasets (not tracked, see Datasets)
│   ├── ISIC2019/
│   └── HAM10000/
├── preprocessing/
│   ├── hair_removal.py
│   └── gwsd.py
├── models/
│   ├── backbones.py         # EfficientNetV2S, Swin, Xception, DenseNet169, DeiT, ResNet50, ViT-S
│   └── clip_attention.py    # Clip+Attention module
├── train.py
├── evaluate.py
├── results/                 # logs, metrics and tables
└── notebooks/
```

## 11. Installation

```bash
git clone https://github.com/vintijingar/Skin-Lesion.git


python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Typical requirements for a project like this: Python 3.9 or newer, a deep learning framework (for example PyTorch), OpenCV for preprocessing, NumPy, pandas and scikit-learn for metrics. A CUDA-capable GPU is strongly recommended.

## 12. Usage


**1. Prepare the data**

```bash
python preprocessing/prepare.py --dataset isic2019 --input data/ISIC2019 --output data/ISIC2019_processed
```

**2. Train a model**

```bash
python train.py --dataset isic2019 --backbone efficientnetv2s --clip_attention --seed 42
```

**3. Evaluate**

```bash
python evaluate.py --dataset isic2019 --checkpoint results/efficientnetv2s_ca_isic2019.pt
```

The evaluation reports accuracy, precision, recall, F1-score, parameter count and throughput.

## 13. Reproducibility

- A fixed random seed (**42**) was used for every reported run.
- All models share the same preprocessing (hair removal + GWSD).
- Baseline and Clip+Attention versions of each backbone use the same data split and settings.
- Throughput depends on hardware, batch size and precision, so absolute values will differ on other machines.

## 14. Limitations

- **Single run:** every result comes from one run with seed 42, so differences of about one point may fall within run-to-run variation. Repeating with several seeds and reporting mean and standard deviation is the next step.
- **Overall metrics only:** per-class results are not yet reported, so performance on rare classes such as VASC, DF and AKIEC is not visible.
- **Two benchmarks:** results are limited to ISIC 2019 and HAM10000, which are public research datasets and not a clinical evaluation.
- **Paper comparison:** the reference model is quoted from the paper and was not retrained here.
- **Not a medical device:** this code is for research and education only and must not be used for diagnosis or treatment decisions.

## 15. Future Work

- Repeat all experiments with multiple seeds and report confidence intervals.
- Add per-class precision, recall and F1, with confusion matrices.
- Apply **few-shot learning** (for example prototype-based or metric-based classifiers) to rare classes such as VASC and DF.
- Test **incremental learning** so that new lesion classes can be added without retraining from scratch or forgetting earlier classes.
- Evaluate cross-dataset generalisation on additional dermoscopy datasets.
- Add interpretability maps (Grad-CAM variants) for the best models.

## 16. Acknowledgements

Thanks to **Dr. Pratik Mazumder**, Assistant Professor at the Indian Institute of Technology Jodhpur, for guidance and for the research direction in few-shot, zero-shot and incremental learning. Thanks also to the ISIC Archive and the creators of HAM10000 for making their data publicly available.


## Contact

Vinti Jingar, MBM University, Jodhpur. 
vintijingar@gmail.com