[diabetes.md](https://github.com/user-attachments/files/35899958/diabetes.md)
# Predicting Diabetes Disease Progression

**Data analysis and machine learning with scikit-learn**

*Author: Your Name · Course: Course Name · Date: Date*

> **Summary:** Using 10 baseline measurements from 442 diabetes patients, I predict how much each patient's disease progressed one year later. A regularized linear model (Lasso) cut typical prediction error by about **27%** versus guessing the average (test RMSE **53.5** vs. **73.2**) and explains about **46%** of the variation in progression. BMI and blood triglycerides are the strongest drivers.

📓 The full code with step-by-step notes is in [`diabetes_progression_analysis.ipynb`](diabetes_progression_analysis.ipynb).

## Contents
1. [Problem and data](#1-problem-and-data)
2. [Exploratory analysis](#2-exploratory-analysis)
3. [Modeling approach](#3-modeling-approach)
4. [Results](#4-results)
5. [What drives progression?](#5-what-drives-progression)
6. [Conclusions and limitations](#6-conclusions-and-limitations)
7. [How to reproduce](#7-how-to-reproduce)

---

## 1. Problem and data

**Question:** Can basic patient information and blood measurements taken at a baseline visit predict how much a patient's diabetes progresses over the following year?

This is a **regression** problem. If clinicians can flag patients likely to progress faster, they can focus monitoring and treatment on them. The dataset (Efron et al., 2004) ships with scikit-learn.

| Column | Meaning |
|---|---|
| `age`, `sex` | Age and sex |
| `bmi` | Body mass index |
| `bp` | Average blood pressure |
| `s1` | Total serum cholesterol |
| `s2` | LDL ("bad") cholesterol |
| `s3` | HDL ("good") cholesterol |
| `s4` | Total cholesterol / HDL ratio |
| `s5` | Log of serum triglycerides |
| `s6` | Blood sugar (glucose) |
| **`progression`** | **Target:** disease progression one year after baseline (range 25 to 346, mean about 152) |

> **Note:** scikit-learn supplies the features already mean-centered and scaled, so values like `bmi = 0.06` are not real BMI units. Features can be compared with each other but not read in real-world units.

There are no missing values and no duplicate rows, so no cleaning was needed.

## 2. Exploratory analysis

### The target
Progression has a single broad peak with a mild tail toward high values and no extreme outliers. A model that ignores all features and predicts the average would typically be off by about 77 points. That is the number to beat.

![Distribution of progression](images/01_target.png)

### Relationships with progression

| Feature | Correlation with progression |
|---|---|
| bmi | 0.59 |
| s5 | 0.57 |
| bp | 0.44 |
| s4 | 0.43 |
| s6 | 0.38 |
| s1 | 0.21 |
| age | 0.19 |
| s2 | 0.17 |
| sex | 0.04 |
| s3 | -0.39 |

![Correlation matrix](images/02_correlation.png)

- **`bmi` (0.59) and `s5` (0.57, log triglycerides)** show the strongest positive relationships, followed by `bp` and `s4`.
- **`s3` (HDL, "good" cholesterol) is negatively related (-0.40)**: higher HDL goes with less progression.
- `sex` shows almost no *direct* relationship with progression (0.04).

![BMI, s5, bp and s3 vs progression](images/03_scatter.png)

BMI and `s5` show a clear upward trend with a lot of scatter. That scatter is why no model here can reach a very high R²: these measurements are informative, but they do not fully determine progression.

### Multicollinearity
The variance inflation factor (VIF) shows how redundant each feature is with the others. Values above roughly 5 to 10 are a warning sign.

| Feature | VIF |
|---|---|
| s1 | 59.2 |
| s2 | 39.2 |
| s3 | 15.4 |
| s5 | 10.1 |
| s4 | 8.9 |
| bmi | 1.5 |
| s6 | 1.5 |
| bp | 1.5 |
| sex | 1.3 |
| age | 1.2 |

The cholesterol measurements **`s1` (total) and `s2` (LDL) are extremely redundant** with each other and with `s3` to `s5`, since total cholesterol is largely made up of its components. This makes plain linear regression coefficients unstable and is the reason I also test regularized models.

## 3. Modeling approach

- **Split:** 80% train / 20% test (random seed 42). The test set is used **once**, at the very end.
- **Validation:** all model selection and tuning use 5-fold cross-validation on the training set only.
- **No leakage:** scaling happens inside scikit-learn pipelines, so it is fit only on training folds.
- **Baseline:** always predict the average training progression.
- **Models compared:** Linear Regression, Ridge, Lasso, SVR (RBF), Random Forest, Gradient Boosting.
- **Metrics:** RMSE (typical error, punishes big misses), MAE (average absolute error), R² (share of variation explained).
- **Tuning:** `GridSearchCV` on Ridge, Lasso and Gradient Boosting.

## 4. Results

### Model comparison (5-fold cross-validation, training data)

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| Lasso | 55.35 | 44.96 | 0.48 |
| Ridge | 55.37 | 45.00 | 0.48 |
| Linear Regression | 55.39 | 45.05 | 0.48 |
| Random Forest | 58.66 | 48.17 | 0.41 |
| SVR (RBF) | 59.37 | 47.10 | 0.40 |
| Gradient Boosting | 61.11 | 49.47 | 0.37 |
| Baseline (mean) | 78.13 | 66.87 | -0.03 |

![Model comparison](images/04_model_comparison.png)

- **Every model beats the baseline** (RMSE about 55 to 61 vs. 78), so the features contain real signal.
- **The three linear models are best and nearly identical.** More flexible models (Random Forest, SVR, Gradient Boosting) did *not* do better. With only 353 training rows and a fairly linear relationship, extra flexibility mostly adds overfitting.
- After tuning, the best Gradient Boosting setup chose trees of depth 1, which makes it nearly additive. When the best non-linear model chooses to be almost linear, that is more evidence the relationship is close to linear.
- **Selected model: Lasso**, by a very small margin in cross-validated RMSE. The margin is smaller than the fold-to-fold variation, so I do not claim it is meaningfully better than Ridge or plain linear regression.

### Final test-set performance (Lasso)

| Metric | Model | Baseline |
|---|---|---|
| RMSE | **53.5** | 73.2 |
| MAE | **42.8** | n/a |
| R² | **0.46** | about 0 |

The test score is in line with the cross-validation estimate, which suggests the model is **not overfit**. About **65%** of test predictions land within 50 points of the true value.

![Predicted vs actual and residuals](images/05_predictions_residuals.png)

- *Predicted vs. actual:* the model captures the general direction but not the precise value.
- *Residuals:* centered on zero with no strong curve, which supports using a linear model. They **fan out for high predictions** (spread of about 44 for the lower half of predictions vs. about 62 for the upper half), so the model is less reliable for patients with high predicted progression.

## 5. What drives progression?

### Permutation importance
Shuffling one feature at a time and measuring how much R² drops shows which features the model relies on.

![Permutation importance](images/06_permutation_importance.png)

| Feature | R² drop when shuffled |
|---|---|
| s5 | 0.245 |
| bmi | 0.223 |
| sex | 0.057 |
| bp | 0.053 |
| s1 | 0.015 |
| s4 | 0.013 |
| s6 | 0.003 |
| s3 | 0.001 |
| s2 | 0.000 |
| age | -0.003 |

- **`s5` and `bmi` dominate.** This matches the exploratory analysis.
- **`sex` is a notable case.** Its raw correlation with progression is near zero, yet shuffling it costs the model noticeably. This is because the model compares patients *at the same BMI, blood pressure and cholesterol levels*, and within such comparisons sex carries information. A weak overall correlation does not mean a variable is useless once other factors are held fixed.
- Error bars are wide for lower-ranked features, so only the top few positions are trustworthy.

### Coefficients of the selected Lasso model

| Feature | Lasso coefficient |
|---|---|
| bmi | 26.2 |
| s5 | 23.1 |
| bp | 16.2 |
| s4 | 7.5 |
| s6 | 2.3 |
| age | 1.3 |
| s2 | 0.0 |
| s3 | -6.4 |
| sex | -10.4 |
| s1 | -11.7 |

Lasso shrinks the unstable cholesterol coefficients (plain linear regression gave `s1` about -44 and `s2` about +25, a sign of offsetting weights on redundant features) and removes `s2` entirely. Higher `bmi`, `s5` and `bp` push predicted progression up. Individual cholesterol coefficients should still be read with caution because those features remain correlated.

## 6. Conclusions and limitations

**Conclusions**
- **Analysis:** BMI and log triglycerides are the strongest indicators of progression, with blood pressure next. HDL is negatively associated with progression. Cholesterol measurements are heavily redundant.
- **Modeling:** a regularized linear model was the best choice, cutting typical error by about 27% versus the baseline.
- **Simple beat complex** on this small, mostly linear dataset.

**Limitations**
- Small sample (442 patients): a different split could shift test R² by several points.
- Moderate predictive power: more than half the variation is unexplained, so key drivers (diet, medication, genetics, exercise) are not in the data.
- Pre-standardized features cannot be interpreted in real-world units.
- Correlation is not causation: these are associations, not effects of changing a measurement.
- Predictions are not accurate enough for individual clinical decisions. **This is a learning project, not a medical tool.**

**Future work:** repeated cross-validation for confidence intervals, interaction terms with regularization, PCA for the correlated cholesterol features, prediction intervals, and validation on an independent cohort.

## 7. How to reproduce

```bash
pip install -r requirements.txt
jupyter notebook diabetes_progression_analysis.ipynb
```

The dataset ships with scikit-learn, so no download is needed. Use **Kernel > Restart & Run All** (random seed 42).

## References
- Efron, B., Hastie, T., Johnstone, I., Tibshirani, R. (2004). *Least Angle Regression.* Annals of Statistics, 32(2), 407-499.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825-2830.
