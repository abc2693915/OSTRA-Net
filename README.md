# OSTRA-Net

Code for the paper *Integrating Clinical Phenotypes and Longitudinal Plasma Osmolarity Using Deep Learning to Predict In-Hospital Mortality in Sepsis: A Multicenter Retrospective Cohort Study*.

The repository contains the OSTRA-Net model and the training code used for the final model. Patient data, split files and trained weights are not tracked by git.

![OSTRA-Net architecture](figures/figure5a_architecture.png)

*Figure 5A. Architecture of OSTRA-Net.*

## Environment

Run all commands from the repository root. Python 3.9 or newer, CPU only.

```bash
pip install -r requirements.txt
```

The reported results were produced with Python 3.9, PyTorch 2.8, scikit-learn 1.9.1, NumPy 2.5.4 and pandas 2.2.3.

## Reproduction

### 1. Prepare the data

The scripts read from `data/` in the project root. Place the following files in `data/`:

| File | Content |
| --- | --- |
| `MIMIC.npz` | MIMIC-IV 3.1 cohort (23,731 patients) |
| `eICU.npz` | eICU-CRD 2.0 cohort (19,162 patients) |
| `Shuguang.npz` | Shuguang Hospital cohort (468 patients) |
| `Mortality_Split.csv` | `icu_stay_id`, `mortality_partition` (`development_70pct` or `internal_validation_30pct`) |
| `Inner_Split.csv` | `array_index`, `subset` (`inner_train` or `inner_tune`) |

Each `.npz` keeps the same row order as the split files and contains at least the following keys:

| Key | Shape | Content |
| --- | --- | --- |
| `clinical26_raw` | n x 26 | 25 P25 variables and baseline SOFA, raw units, NaN allowed |
| `phenotype_probability` | n x 4 | phenotype probabilities for α, β, γ and δ, rows sum to 1 |
| `sequence_raw` | n x 4 x 1 | cOsm at T1–T4, NaN where not measured |
| `sequence_mask` | n x 4 x 1 | 1 where cOsm is observed, 0 otherwise |
| `outcome` | n | in-hospital death |

`MIMIC.npz`, `Mortality_Split.csv` and `Inner_Split.csv` must follow the same patient row order; `array_index` in `Inner_Split.csv` is the row position in `MIMIC.npz`. `eICU.npz` and `Shuguang.npz` are evaluated on all rows. Other keys in the `.npz` files are ignored.

`preprocessing.json` stores the constants for the two stages: `selection` is used in inner tuning and `final` in final training and evaluation. Clinical values are filled with the stored medians and standardized; cOsm values are standardized and set to 0 when missing, while `sequence_mask` keeps the observation status.

MIMIC-IV and eICU-CRD are available from PhysioNet to credentialed users. Access to the Shuguang cohort requires institutional approval. None of these records are distributed here.

![Study design](figures/figure1_study_design.png)

*Figure 1. Study design and analytical workflow.*

### 2. Train and evaluate

```bash
python train.py
```

The script runs the final training procedure:

1. Load `MIMIC.npz` with the `selection` constants, the 70:30 split and the inner split.
2. For each positive-class weight multiplier λ in {0.5, 0.75, 1.25}, train on `inner_train` with dropout 0.3 and seed 20260814 for up to 60 epochs. After each epoch, compute AUROC, AP and Brier on `inner_tune` and keep the epoch with the highest AUROC. Stop after 8 epochs without an AUROC improvement (tolerance 1e-5).
3. Select λ by the highest inner-tuning AUROC, then higher AP, then lower Brier. The paper configuration is λ = 0.5 at epoch 20 (inner-tuning AUROC 0.8297).
4. Refit from scratch on the 70% development split (16,611 patients) with the selected λ and epoch using seeds 20260814, 20260815 and 20260816. Training minimizes the class-weighted binary cross-entropy with positive-class weight `w+ = λ * N0 / N1`, where `N0` and `N1` are the survivor and death counts in the training split. The optimizer is Adam (learning rate 0.001, weight decay 0.0001), batch size is 256 and the gradient norm is clipped at 5.
5. For each seed, subtract `log(w+)` from the logit before applying the sigmoid, then average the three probabilities.
6. Evaluate the averaged prediction on the MIMIC-IV internal validation split (7,120 patients) and on all patients of eICU-CRD and Shuguang.

Outputs:

- `models/seed20260814.pt`, `models/seed20260815.pt`, `models/seed20260816.pt`
- `results/selected_config.json` (selected multiplier, dropout, epoch and inner-tuning metrics)
- `results/training_metrics.csv` (`cohort`, `n`, `events`, `auroc`, `ap`, `brier`)

Reference values are in `results/reference_metrics.csv`. Expected performance of the reproduced model:

| Cohort | n | Events | AUROC | AP | Brier |
| --- | --- | --- | --- | --- | --- |
| MIMIC-IV internal validation | 7,120 | 926 | 0.834 | 0.440 | 0.091 |
| eICU-CRD | 19,162 | 2,634 | 0.758 | 0.358 | 0.105 |
| Shuguang | 468 | 146 | 0.800 | 0.676 | 0.178 |

Compare the three rows of `results/training_metrics.csv` with `results/reference_metrics.csv` or with the table above. Values should match to three decimal places; the fourth decimal can shift with data version, library version or hardware.

## Results in the paper

![OSTRA-Net validation](figures/figure5_validation.png)

*Figure 5B–D. Discrimination, calibration and decision curves; performance estimates with 95% CIs; grouped SHAP contributions.*

Discrimination and prediction error of OSTRA-Net and the three comparators in Table S8a of the manuscript:

| Cohort | Model | AUROC (95% CI) | AP (95% CI) | Brier (95% CI) |
| --- | --- | --- | --- | --- |
| MIMIC-IV | OSTRA-Net | 0.834 (0.820–0.847) | 0.440 (0.408–0.475) | 0.091 (0.086–0.096) |
| MIMIC-IV | LR-All | 0.815 (0.801–0.829) | 0.420 (0.389–0.455) | 0.093 (0.088–0.098) |
| MIMIC-IV | MLP-All | 0.831 (0.819–0.844) | 0.436 (0.404–0.470) | 0.091 (0.087–0.096) |
| MIMIC-IV | GRU-All | 0.827 (0.814–0.840) | 0.432 (0.399–0.467) | 0.091 (0.087–0.096) |
| eICU-CRD | OSTRA-Net | 0.758 (0.748–0.768) | 0.358 (0.340–0.378) | 0.105 (0.102–0.108) |
| eICU-CRD | LR-All | 0.753 (0.743–0.763) | 0.354 (0.336–0.374) | 0.105 (0.101–0.108) |
| eICU-CRD | MLP-All | 0.759 (0.749–0.768) | 0.359 (0.341–0.380) | 0.105 (0.102–0.108) |
| eICU-CRD | GRU-All | 0.757 (0.747–0.766) | 0.362 (0.344–0.381) | 0.104 (0.101–0.107) |
| Shuguang | OSTRA-Net | 0.800 (0.754–0.843) | 0.676 (0.604–0.748) | 0.178 (0.154–0.202) |
| Shuguang | LR-All | 0.788 (0.742–0.830) | 0.658 (0.583–0.731) | 0.205 (0.178–0.234) |
| Shuguang | MLP-All | 0.799 (0.754–0.841) | 0.686 (0.615–0.754) | 0.176 (0.152–0.200) |
| Shuguang | GRU-All | 0.788 (0.742–0.832) | 0.662 (0.585–0.735) | 0.198 (0.171–0.225) |

`train.py` reproduces the OSTRA-Net rows. LR-All, MLP-All and GRU-All are reported for comparison; their code is not part of this repository.
