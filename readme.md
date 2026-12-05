# Skin Lesion Classification: Benchmarking Backbones with and without Clip+Attention

Summer internship project at the **Indian Institute of Technology Jodhpur**, supervised by **Dr. Pratik Mazumder** (Assistant Professor).
Author: **Vinti Jingar**, MBM University, Jodhpur. Duration: 1 June 2026 to 15 July 2026.

This repository contains the code behind my internship report, *Deep Learning for Multi-Class Skin Lesion Classification: A Study of TransXV2S-Net and its Relevance to Few-Shot and Incremental Learning*. I studied the paper **TransXV2S-Net** (Saeed et al., *Knowledge-Based Systems*, vol. 337, 2026) and benchmarked **seven backbone networks, each with and without a Clip+Attention module, on two datasets (ISIC 2019 and HAM10000)**. That gives **28 training runs**, and every run has its own script in this repository.

> **Research use only.** None of the models here has been validated for clinical use. Do not use them for diagnosis or treatment decisions.

---

## Table of Contents

1. [Quick Start](#1-quick-start)
2. [Repository Structure](#2-repository-structure)
3. [Datasets and Folder Layout](#3-datasets-and-folder-layout)
4. [Environment Setup](#4-environment-setup)
5. [How to Run Each Result](#5-how-to-run-each-result)
6. [What Each Script Does](#6-what-each-script-does)
7. [Clip+Attention Module](#7-clip-attention-module)
8. [Experimental Setup](#8-experimental-setup)
9. [Results](#9-results)
10. [Key Findings](#10-key-findings)
11. [Reading the Output and Matching It to the Report](#11-reading-the-output-and-matching-it-to-the-report)
12. [Reproducibility Notes and Known Limitations](#12-reproducibility-notes-and-known-limitations)
13. [Future Work](#13-future-work)
14. [References](#14-references)
15. [Acknowledgements, License and Contact](#15-acknowledgements-license-and-contact)

---

## 1. Quick Start

```bash
git clone https://github.com/vintijingar/Skin-Lesion.git
cd Skin-Lesion

python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Put the dataset folders in place (Section 3)
# 2. Edit the dataset paths at the top of the script you want to run (Section 5)
# 3. Run one script = one result:
python isic2019_dataset/efficient_gwsd_new160.py
```

A CUDA GPU is strongly recommended. Each script trains one model, evaluates it on the test split, and prints the final accuracy, precision, recall, F1-score and throughput.

## 2. Repository Structure

```text
Skin-Lesion/
├── README.md
├── requirements.txt
├── run_all.sh                 # runs every script and saves a log for each
├── isic2019_dataset/          # 14 scripts: 7 backbones x 2 variants on ISIC 2019
│   ├── efficientv2s_90.py
│   ├── efficient_gwsd_new160.py
│   ├── xception_new102.py
│   ├── xception_gwsd_new176.py
│   ├── resnet_new116.py
│   ├── resnet50_gwsd_new175.py
│   ├── densenet169_new100.py
│   ├── densenet_fc_new112.py
│   ├── swin_transformer_new104.py
│   ├── swin_transformer_fc_new111.py
│   ├── deit_new113.py
│   ├── deit_attention_clip_new114.py
│   ├── vits_gwsd_new131.py
│   └── vits_attention_clip_gwsd_new132.py
├── ham_dataset/               # 14 scripts: 7 backbones x 2 variants on HAM10000
│   ├── efficient_ham_new119.py
│   ├── efficient_gwsd_new152.py
│   ├── xception_ham_new125.py
│   ├── xception_attention_clip_ham_new126.py
│   ├── resnet50_ham_new127.py
│   ├── resnet50_attention_clip_ham_new128.py
│   ├── densenet169_ham_new123.py
│   ├── densenet169_attention_clip_ham_new124.py
│   ├── swin_transformer_ham_new121.py
│   ├── swin_attention_clip_ham_new122.py
│   ├── deit_ham_new129.py
│   ├── deit_attention_clip_ham_new130.py
│   ├── vits_ham_new133.py
│   └── vits_attention_clip_ham_new134.py
└── report/
    └── Internship_Report_IIT_J.pdf    # the final internship report
```

Each script is **self-contained**: it defines the data loading, the model, the training loop and the evaluation. There is no shared package to import, so you can run any script on its own.

## 3. Datasets and Folder Layout

| Dataset | Images | Classes |
|---|---|---|
| ISIC 2019 | 25,331 original (50,662 after adding the preprocessed copies) | 8: NV, MEL, BCC, BKL, AKIEC, SCC, VASC, DF |
| HAM10000 | 10,015 | 7: NV, MEL, BKL, BCC, AKIEC, VASC, DF |

Both datasets are strongly imbalanced. In ISIC 2019 the largest class (nevi, 12,875 images) is about 53.9 times larger than the smallest (dermatofibroma, 239 images). In HAM10000 the maximum ratio is about 58.3 to 1.

**Download** (the datasets are not included in this repository; please accept their licences):

- ISIC 2019: https://challenge.isic-archive.com/data/
- HAM10000: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T

**Expected folder layout.** The scripts read images with `torchvision.datasets.ImageFolder`, so each dataset needs one sub-folder per class, and every run needs **two** copies of the data:

```text
<data_root>/
├── trainisic2019/                 # original images, one folder per class
│   ├── NV/  MEL/  BCC/  BKL/  AKIEC/  SCC/  VASC/  DF/
└── trainisic2019_gwsd_FINAL_SAFE/ # the same images after hair removal + GWSD
    ├── NV/  MEL/  BCC/  BKL/  AKIEC/  SCC/  VASC/  DF/
```

- Class folder names are mapped to the eight class labels inside the script (for example `AK` is treated as `AKIEC` and `Melanoma` as `MEL`).
- Processed files must keep the original file name with a `_gwsd` or `_augmented` suffix, because the scripts use the file name to link each processed image to its original, so that processed copies of validation and test images are not used for training.
- **Preprocessing code is not part of this repository.** Hair removal and GWSD were run separately, and the scripts expect the processed folder to exist already. See Section 12.

## 4. Environment Setup

- Python 3.9 or newer.
- PyTorch with CUDA support, torchvision, Hugging Face Transformers (for the frozen CLIP text encoder), scikit-learn, NumPy and Pillow. See `requirements.txt`.
- On the first run the Clip+Attention scripts download `openai/clip-vit-base-patch32` from the Hugging Face Hub, so an internet connection is needed once.
- The scripts print the device they use at start-up (`CUDA GPU engine locked on: cuda`). They also run on CPU, but training will be very slow.

## 5. How to Run Each Result

**Step 1: edit the paths.** The scripts contain hard-coded paths, so open the script and change the variables near the top to match your machine, for example:

```python
ORIGINAL_DIR = '/DATA/intern/internproject/trainisic2019'
GWSD_DIR     = '/DATA/intern/internproject/trainisic2019_gwsd_FINAL_SAFE'
```

The path where the trained weights are saved (a `.pth` file) is also set inside each script.

**Step 2: run the script for the result you want.**

```bash
python <folder>/<script>.py
```

**Step 3: read the output.** At the end the script prints a per-class table and an overall row, and the inference throughput (Section 11).

**Run everything** (28 runs, one log file per script in `logs/`):

```bash
bash run_all.sh
```

The table below maps every script to its result. `Acc`, `Pre`, `Re` and `F1` are macro-averaged percentages on the test split, `Param` is the number of trainable parameters in millions, and `Thr` is inference throughput in images per second.

### 5.1 ISIC 2019 (14 runs)

| # | Backbone | Variant | Script | Acc | Pre | Re | F1 | Param (M) | Thr (img/s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | EfficientNetV2S | Baseline | `isic2019_dataset/efficientv2s_90.py` | 87.49 | 80.66 | 82.53 | 81.34 | 20.18 | 1307.32 |
| 2 | EfficientNetV2S | + Clip+Attention | `isic2019_dataset/efficient_gwsd_new160.py` | 90.53 | 85.63 | 88.08 | 86.40 | 25.14 | 1411.91 |
| 3 | Xception | Baseline | `isic2019_dataset/xception_new102.py` | 87.43 | 79.99 | 83.04 | 81.22 | 20.82 | 2084.77 |
| 4 | Xception | + Clip+Attention | `isic2019_dataset/xception_gwsd_new176.py` | 89.84 | 85.05 | 85.25 | 84.69 | 29.58 | 1941.91 |
| 5 | ResNet50 | Baseline | `isic2019_dataset/resnet_new116.py` | 84.31 | 75.37 | 78.53 | 76.24 | 23.52 | 2187.31 |
| 6 | ResNet50 | + Clip+Attention | `isic2019_dataset/resnet50_gwsd_new175.py` | 88.10 | 82.02 | 81.84 | 81.35 | 30.81 | 2149.74 |
| 7 | DenseNet169 | Baseline | `isic2019_dataset/densenet169_new100.py` | 82.59 | 75.39 | 75.61 | 75.34 | 12.49 | 1050.04 |
| 8 | DenseNet169 | + Clip+Attention | `isic2019_dataset/densenet_fc_new112.py` | 85.22 | 79.90 | 79.44 | 79.29 | 15.62 | 1128.33 |
| 9 | Swin Transformer | Baseline | `isic2019_dataset/swin_transformer_new104.py` | 85.00 | 79.64 | 78.54 | 78.94 | 48.84 | 409.83 |
| 10 | Swin Transformer | + Clip+Attention | `isic2019_dataset/swin_transformer_fc_new111.py` | 83.84 | 81.24 | 73.59 | 76.78 | 50.34 | 412.80 |
| 11 | DeiT | Baseline | `isic2019_dataset/deit_new113.py` | 77.11 | 69.80 | 66.87 | 67.63 | 5.50 | 3981.68 |
| 12 | DeiT | + Clip+Attention | `isic2019_dataset/deit_attention_clip_new114.py` | 76.69 | 66.61 | 64.69 | 65.47 | 8.03 | 3434.31 |
| 13 | ViT-S | Baseline | `isic2019_dataset/vits_gwsd_new131.py` | 78.49 | 70.24 | 64.77 | 66.94 | 21.61 | 2033.65 |
| 14 | ViT-S | + Clip+Attention | `isic2019_dataset/vits_attention_clip_gwsd_new132.py` | 76.16 | 67.04 | 59.71 | 62.11 | 22.48 | 1972.87 |

### 5.2 HAM10000 (14 runs)

| # | Backbone | Variant | Script | Acc | Pre | Re | F1 | Param (M) | Thr (img/s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | EfficientNetV2S | Baseline | `ham_dataset/efficient_ham_new119.py` | 87.62 | 85.98 | 78.95 | 81.96 | 20.18 | 1408.28 |
| 2 | EfficientNetV2S | + Clip+Attention | `ham_dataset/efficient_gwsd_new152.py` | 89.54 | 84.65 | 87.75 | 86.02 | 25.41 | 1252.53 |
| 3 | Xception | Baseline | `ham_dataset/xception_ham_new125.py` | 86.33 | 77.21 | 76.50 | 76.20 | 20.82 | 2074.97 |
| 4 | Xception | + Clip+Attention | `ham_dataset/xception_attention_clip_ham_new126.py` | 86.83 | 85.06 | 78.30 | 81.01 | 22.66 | 1973.11 |
| 5 | ResNet50 | Baseline | `ham_dataset/resnet50_ham_new127.py` | 85.83 | 83.52 | 75.37 | 78.40 | 23.52 | 2169.30 |
| 6 | ResNet50 | + Clip+Attention | `ham_dataset/resnet50_attention_clip_ham_new128.py` | 85.13 | 76.14 | 78.77 | 77.15 | 25.36 | 2009.22 |
| 7 | DenseNet169 | Baseline | `ham_dataset/densenet169_ham_new123.py` | 85.63 | 78.80 | 75.31 | 76.53 | 12.49 | 1100.69 |
| 8 | DenseNet169 | + Clip+Attention | `ham_dataset/densenet169_attention_clip_ham_new124.py` | 85.83 | 77.79 | 75.46 | 76.28 | 15.62 | 962.03 |
| 9 | Swin Transformer | Baseline | `ham_dataset/swin_transformer_ham_new121.py` | 83.43 | 73.59 | 67.71 | 68.89 | 48.84 | 410.62 |
| 10 | Swin Transformer | + Clip+Attention | `ham_dataset/swin_attention_clip_ham_new122.py` | 85.33 | 76.93 | 79.37 | 77.86 | 50.34 | 412.17 |
| 11 | DeiT | Baseline | `ham_dataset/deit_ham_new129.py` | 81.24 | 66.27 | 63.64 | 64.15 | 21.61 | 2049.47 |
| 12 | DeiT | + Clip+Attention | `ham_dataset/deit_attention_clip_ham_new130.py` | 79.34 | 64.97 | 67.69 | 66.04 | 22.48 | 1936.07 |
| 13 | ViT-S | Baseline | `ham_dataset/vits_ham_new133.py` | 81.44 | 70.86 | 71.64 | 71.02 | 21.61 | 2039.33 |
| 14 | ViT-S | + Clip+Attention | `ham_dataset/vits_attention_clip_ham_new134.py` | 80.44 | 65.40 | 64.62 | 64.53 | 22.48 | 1805.59 |

> Scripts are named by the order in which they were written, so the file names do not always show the variant. The variant column above is the one used in the report. To check which scripts use Clip+Attention, run `grep -l "CLIPModel" isic2019_dataset/*.py ham_dataset/*.py`. Scripts that contain `CLIPModel` are the Clip+Attention runs, and the others are the baselines.

## 6. What Each Script Does

1. Loads the original and GWSD-processed images and builds the training, validation and test splits (random split by file name with seed 42).
2. Builds the model: a pretrained backbone, optionally with the Clip+Attention module.
3. Trains with cross-entropy loss and the Adamax optimiser, with a learning-rate scheduler and early stopping.
4. Evaluates on the test split and prints per-class and overall metrics, and measures inference throughput.

## 7. Clip+Attention Module

The Clip+Attention module uses a frozen CLIP ViT-B/32 text encoder to embed a short textual description of each lesion class. The image features of the backbone and the class text embeddings are projected into a shared 2048-dimensional space and L2-normalised. A parameter-free attention step computes a softmax over scaled cosine similarities between each image and the class descriptions. These weights build a text context vector, which is added to the visual features. The final class scores are the scaled cosine similarity between the fused features and the text embeddings, so the classifier stays aligned with CLIP's text space instead of using a separate linear layer.

CLIP itself is frozen, so the parameters it contributes are not trained and are not counted in the `Param` column.

## 8. Experimental Setup

| Item | Setting |
|---|---|
| Datasets | ISIC 2019 and HAM10000 |
| Backbones | EfficientNetV2S, Xception, ResNet50, DenseNet169, Swin Transformer, DeiT, ViT-S |
| Variants | Baseline, and baseline with Clip+Attention |
| Preprocessing | Hair removal and GWSD (same for all runs) |
| Runs | One run per configuration: 7 backbones x 2 variants x 2 datasets = 28 |
| Image size | 128 x 128 |
| Augmentation | Random horizontal and vertical flip (training only); ImageNet mean and standard deviation normalisation |
| Loss and optimiser | Cross-entropy, Adamax, learning rate 0.001 |
| Training schedule | Up to 25 epochs, batch size 16; ReduceLROnPlateau (factor 0.5, patience 1); early stopping (patience 3, on validation loss) |
| Split (ISIC 2019) | 38,755 train / 6,840 validation / 5,067 test; random split by file name, seed 42, not stratified |
| Metrics | Accuracy, macro precision, macro recall, macro F1, parameters (M), throughput (img/s) |
| Throughput | Forward pass only on the test set, batch size 16, with GPU synchronisation |
| Framework | PyTorch, torchvision, Hugging Face Transformers, scikit-learn, Pillow |

These settings come from the EfficientNetV2S + Clip+Attention script. The other scripts follow the same structure, and the report lists the same settings for all runs. The settings follow the training setup reported in the TransXV2S-Net paper (128 x 128 input, Adamax, learning rate 0.001, batch size 16, up to 25 epochs).

## 9. Results

The two tables in Section 5 contain every result. The five best models on each dataset, ranked by accuracy, are:

**ISIC 2019**

1. **EfficientNetV2S + Clip+Attention**: 90.53% accuracy, 86.40% F1
2. **Xception + Clip+Attention**: 89.84% accuracy, 84.69% F1
3. **ResNet50 + Clip+Attention**: 88.10% accuracy, 81.35% F1
4. **EfficientNetV2S**: 87.49% accuracy, 81.34% F1
5. **Xception**: 87.43% accuracy, 81.22% F1

**HAM10000**

1. **EfficientNetV2S + Clip+Attention**: 89.54% accuracy, 86.02% F1
2. **EfficientNetV2S**: 87.62% accuracy, 81.96% F1
3. **Xception + Clip+Attention**: 86.83% accuracy, 81.01% F1
4. **Xception**: 86.33% accuracy, 76.20% F1
5. **DenseNet169 + Clip+Attention**: 85.83% accuracy, 76.28% F1

For comparison, the paper reports **95.26% accuracy, 94.32% F1, 60.69 M parameters and 142.96 images per second** for TransXV2S-Net on ISIC 2019. My best model is about 4.7 points below it in accuracy, but uses about 41% of the parameters and runs about 10 times faster. The comparison is indicative only, because training setups, splits and hardware differ.

### Change from adding Clip+Attention (percentage points)

| Backbone | ISIC 2019 ΔAcc | ISIC 2019 ΔF1 | HAM10000 ΔAcc | HAM10000 ΔF1 |
|---|---|---|---|---|
| EfficientNetV2S | +3.04 | +5.06 | +1.92 | +4.06 |
| Xception | +2.41 | +3.47 | +0.50 | +4.81 |
| ResNet50 | +3.79 | +5.11 | −0.70 | −1.25 |
| DenseNet169 | +2.63 | +3.95 | +0.20 | −0.25 |
| Swin Transformer | −1.16 | −2.16 | +1.90 | +8.97 |
| DeiT | −0.42 | −2.16 | −1.90 | +1.89 |
| ViT-S | −2.33 | −4.83 | −1.00 | −6.49 |

## 10. Key Findings

- **Best own model:** EfficientNetV2S with Clip+Attention was the best on both datasets (90.53% accuracy and 86.40% F1 on ISIC 2019; 89.54% and 86.02% on HAM10000).
- **CNNs benefit most:** on ISIC 2019, Clip+Attention improved all four CNN backbones by 2.41 to 3.79 points of accuracy.
- **Plain Transformers do not benefit:** Swin, DeiT and ViT-S lost accuracy on ISIC 2019, and DeiT and ViT-S were the weakest models overall. This is consistent with Transformers needing more data than these imbalanced datasets provide.
- **Less consistent on HAM10000:** the module helped four backbones and reduced accuracy for three, so a gain on one dataset does not always carry over to another.
- **Cost of the module:** it adds about 0.9 to 8.8 M parameters on ISIC 2019, with small and mixed changes in throughput.
- **Accuracy versus speed:** the paper's model is the most accurate but among the slowest. A small CNN with a light attention module gets within about five points of it at about a tenth of the inference cost.

## 11. Reading the Output and Matching It to the Report

At the end of each run the script prints:

```text
Class      Accuracy %   Precision %   Recall %   F1-Score %
------------------------------------------------------------
0 AKIEC    ...
...
Overall    <accuracy>   <macro P>     <macro R>  <macro F1>
Inference Throughput: <value> images/second
```

- The **Overall** row gives the `Acc`, `Pre`, `Re` and `F1` columns of the tables above (accuracy, and macro-averaged precision, recall and F1).
- The **per-class rows** give per-class accuracy (recall), precision, recall and F1. The report does not analyse them yet, but they are printed by every run and are the starting point for the rare-class analysis in the future work.
- `Param` comes from the parameter count printed at the start of the run (the trainable parameters, without the frozen CLIP encoder).

Exact numbers may differ slightly between runs (Section 12).

## 12. Reproducibility Notes and Known Limitations

- **Seed:** seed 42 is used for the train, validation and test split (`np.random.seed(42)` before shuffling the file names). Model initialisation and data-loader shuffling are not seeded in the script that was reviewed, so re-running a script can give slightly different numbers.
- **Single run:** every result comes from one run, so differences of about one point may be within run-to-run variation. Repeating with several seeds and reporting mean and spread is the next step.
- **Possible overlap between splits:** the training set contains original and GWSD-processed copies. The split is made by file name, and a check that no original and processed copies of the same image fall into different splits has not been completed. If they do, the test results could be optimistic.
- **Checkpoint selection:** the scripts save the model weights after every epoch, so the final test evaluation uses the weights of the last epoch that was run, not the best epoch on the validation set.
- **No per-class analysis yet:** per-class results are printed by each script but have not been analysed, so behaviour on rare classes (VASC, DF, AKIEC) is not yet known for my models.
- **Preprocessing code:** the hair-removal and GWSD code is not included here. The processed folders were prepared separately.
- **Parameter counts:** for a few models the parameter count differs between the two datasets even though the architecture is nominally the same (for example DeiT), so some size comparisons should be treated with care.
- **Throughput** depends on the GPU, batch size and image size, and is only comparable between models measured under the same conditions.
- **Paper comparison:** the TransXV2S-Net numbers are taken from the paper and were not retrained here.
- **Research only:** no claim of clinical readiness is made.

## 13. Future Work

- Repeat all runs with several seeds and report mean and standard deviation.
- Analyse per-class precision, recall and F1, with confusion matrices, especially for VASC, DF and AKIEC.
- Check that the splits contain no duplicated or near-duplicated images, and select checkpoints on validation performance.
- Reproduce TransXV2S-Net or a lightweight version of it with a controlled setup.
- Apply **few-shot learning** (prototype-based or metric-based classifiers) to rare classes.
- Test **incremental learning** so that new lesion classes can be added without retraining from scratch or forgetting earlier classes.
- Evaluate cross-dataset generalisation on additional dermoscopy datasets.

## 14. References

1. A. Saeed, K. Shehzad, M. G. A. Malik, S. Ahmed and A. T. Azar, "TransXV2S-NET: A novel hybrid deep learning architecture with dual-contextual graph attention for multi-class skin lesion classification," *Knowledge-Based Systems*, vol. 337, 115407, 2026. https://doi.org/10.1016/j.knosys.2026.115407
2. ISIC 2019 Skin Lesion Classification Challenge dataset, International Skin Imaging Collaboration. https://challenge.isic-archive.com/
3. P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, 180161, 2018.
4. Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," ICCV, 2021.
5. M. Tan and Q. Le, "EfficientNetV2: Smaller Models and Faster Training," ICML, 2021.
6. F. Chollet, "Xception: Deep Learning with Depthwise Separable Convolutions," CVPR, 2017.
7. A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML, 2021.

The full reference list is in the report in `report/`.

## 15. Acknowledgements, License and Contact

Thanks to **Dr. Pratik Mazumder**, Assistant Professor at the Indian Institute of Technology Jodhpur, for guidance and for the research direction in few-shot, zero-shot and incremental learning. Thanks also to the ISIC Archive and the creators of HAM10000 for making their data publicly available.

**License:** not specified. Please contact the author before reusing the code. The datasets are covered by their own licences and are not redistributed here.

**Contact:** Vinti Jingar, MBM University, Jodhpur. vintijingar@gmail.com
