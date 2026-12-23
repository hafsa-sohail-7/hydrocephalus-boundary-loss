# Boundary-Aware Loss Functions for Lateral Ventricle Segmentation (OASIS-3)

We compare three training losses for 2D lateral-ventricle segmentation in T1-weighted brain MRI. The U-Net, the folds and the training schedule are the **same** for all three.

| ID | Loss |
|---|---|
| A (baseline) | Dice |
| B | Dice + 0.5 x Boundary |
| C | Dice + 0.01 x Hausdorff (distance-transform version) |

![Pipeline](results/block_diagram.png)

**Important:** OASIS-3 is a study of ageing and Alzheimer's disease, not hydrocephalus. The masks are FreeSurfer labels (4 and 43), not manual labels.

## Results

40 subjects, 3,758 slices, 5-fold cross-validation by subject (28 train / 4 validation / 8 test in each fold). Every subject is tested once. Values are mean ± SD over the 40 subjects.

| Loss | Dice (= F1) | IoU | HD (px) | HD95 (px) | ASSD (px) | Empty predictions | p Dice | p HD |
|---|---|---|---|---|---|---|---|---|
| Dice (baseline) | 0.9188 ± 0.0302 | 0.8586 ± 0.0437 | 2.96 ± 1.50 | 2.11 ± 1.12 | 0.34 ± 0.23 | 8 | - | - |
| **Dice + Boundary** | **0.9247 ± 0.0248** | **0.8662 ± 0.0388** | **2.65 ± 1.28** | **1.86 ± 0.92** | **0.29 ± 0.18** | **3** | **0.008** | 0.114 |
| Dice + Hausdorff | 0.9170 ± 0.0352 | 0.8565 ± 0.0492 | 2.83 ± 1.60 | 2.08 ± 1.26 | 0.35 ± 0.31 | 16 | 0.602 | 0.602 |

p-values: paired Wilcoxon test over subjects against the baseline, with Holm correction over the 4 tests.

- Dice + Boundary gives a small but **significant** Dice gain (0.006).
- Its lower Hausdorff distance is **not significant** after correction.
- Dice + Hausdorff gives **no significant** change.

Distances are undefined for an empty prediction, so those slices are left out of HD, HD95 and ASSD. They still count in Dice and IoU.

![Qualitative results](results/qualitative_gradcam.png)

## Files

```
src/        preprocessing, dataset, U-Net, losses, metrics, training, evaluation, Grad-CAM
notebooks/  the Colab notebook that made the results, with its outputs
splits/     folds.json: the subjects in each fold
results/    tables, p-values and figures
weights/    put the downloaded weights here
```

## Trained weights

Download: https://drive.google.com/drive/folders/1b52aDc2HLVgKFeM0J6AsC8_kav-hErMH?usp=sharing

Put the 15 folders (`dice_fold1` ... `dice_hausdorff_fold5`) in `weights/`. Each folder has `best.pt`, the epoch with the best validation Dice.

## Setup

```bash
git clone https://github.com/hafsa-sohail-7/hydrocephalus-boundary-loss.git
cd hydrocephalus-boundary-loss
pip install -r requirements.txt
```

A GPU is recommended. The results were made on Google Colab with a T4 GPU.

## Data

The scans are **not** in this repository, because OASIS-3 has a data use agreement. Ask for access at https://www.oasis-brains.org. Then export the FreeSurfer session list as a CSV, create a temporary NITRC-IR token, and run:

```bash
export NITRC_ALIAS=<alias> NITRC_SECRET=<secret>
python -m src.download_oasis3 --csv freesurfer_list.csv --out data/raw --n 40 --seed 42
```

Never upload the alias, the secret or the scans.

## Run

Run these commands from the main folder:

```bash
python -m src.preprocess   # slices, masks, 5 folds, sample grid
python -m src.train        # 3 losses x 5 folds = 15 runs; run again to resume
python -m src.evaluate     # tables, p-values, confusion matrices, training curves
python -m src.explain      # predictions, error maps, Grad-CAM
```

You can also open `notebooks/oasis3_40_subjects_5fold.ipynb` in Colab and click **Runtime > Run all**. It expects the scans in `AI_PROJECT/data/raw` in your Google Drive.

The code in `src/` is the notebook code, split into files. Results can differ slightly between GPUs and library versions.

## Limitations

40 subjects, one seed, untuned loss weights, 2D slices, FreeSurfer labels and no hydrocephalus patients.

## Acknowledgement

Data were provided by OASIS-3: Longitudinal Multimodal Neuroimaging: Principal Investigators: T. Benzinger, D. Marcus, J. Morris; NIH P30 AG066444, P50 AG00561, P30 NS09857781, P01 AG026276, P01 AG003991, R01 AG043434, UL1 TR000448, R01 EB009352. AV-45 doses were provided by Avid Radiopharmaceuticals, a wholly owned subsidiary of Eli Lilly.
