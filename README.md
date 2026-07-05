# Bone Fracture Classification in X-rays: The Impact of Classical Preprocessing on CNNs

A controlled experiment on how classical computer-vision preprocessing techniques (CLAHE, Canny, Sobel) affect the performance of a CNN trained to classify bone fractures in X-ray radiographs.

Course project for **Computer Vision (PUCRS, 2026/1)** — with an accompanying [paper (in Portuguese)](paper/paper_pt-BR.pdf).

## Key result

Adaptive contrast enhancement (**CLAHE**) beats the raw-pixel baseline by more than 2 percentage points on the test set, while edge-only representations (Canny, Sobel) bring no consistent gain — evidence that *enhancing* information helps the network, but *discarding* intensity information does not.

| Preprocessing | Val Acc | Test Acc | Test F1 |
|---------------|---------|----------|---------|
| Baseline (grayscale + normalization) | 0.9537 | 0.9401 | 0.9398 |
| **CLAHE** | 0.9537 | **0.9623** | **0.9624** |
| Canny | 0.9262 | 0.9452 | 0.9451 |
| Sobel | 0.9400 | 0.9384 | 0.9382 |
| CLAHE + Canny | 0.9383 | 0.9315 | 0.9316 |
| CLAHE + Sobel | 0.9434 | 0.9572 | 0.9571 |

![The six preprocessing strategies applied to the same radiograph](figures/preprocessing.png)

## Why the data work matters here

The public dataset ([Bone Fracture Multi-Region X-ray Data](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data), Kaggle) ships with **6,693 exact duplicate images — 63.3% of the 10,581 files**, detected via MD5 hashing. Duplicates shared between train and test cause data leakage and inflate reported performance, so all experiments run on the **3,888 unique images** only:

- Stratified 70/15/15 train/val/test split (fixed seed = 42), with an explicit check that no image appears in two splits.
- 303 distinct resolutions found → all images resized to 224×224 and normalized with ImageNet statistics.

![Class distribution per split](figures/class_distribution.png)

## Method

- **Model:** a deliberately lightweight CNN (three 3×3 conv blocks with 32/64/128 filters, ReLU + 2×2 max-pooling; flatten → 256-unit dense layer with dropout 0.5 → 2 outputs), so that performance differences are attributable to the preprocessing, not architecture capacity.
- **Training:** identical protocol for all six experiments — Adam (lr 1e-4), cross-entropy, batch 32, up to 12 epochs, `ReduceLROnPlateau` (factor 0.5, patience 2), early stopping on validation loss (patience 4), best checkpoint restored for evaluation, seed reset before every run.
- **Evaluation:** accuracy, weighted F1, per-class precision/recall, confusion matrices, and qualitative inspection of misclassified images.

![Confusion matrices for all experiments](figures/confusion_matrices.png)

## Repository structure

```
fracture_classification.ipynb   # full pipeline: download → dedup → splits → training → evaluation
figures/                        # figures from the paper
paper/paper_pt-BR.pdf           # accompanying paper (Portuguese)
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook fracture_classification.ipynb
```

The notebook downloads the dataset automatically via `kagglehub` (a Kaggle account/token is required). A GPU is recommended but not required — the model is small.

Trained checkpoints (~98 MB each) are not tracked in the repo; rerunning the notebook reproduces them from the fixed seed.

## Authors

Henrique Collatto, João Pedro Fossa, and Vinicius Quintian — PUCRS.
