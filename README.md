# Real Estate Price Prediction with Statistical Learning (R)

Predicting house price per unit area from location, age and nearby amenities, and choosing the model with the **smallest test error**.

This was a team project for **EAS 508: Statistical Learning** at the **University at Buffalo** (Fall 2026). This repository contains my part of the project: the analysis of the Real Estate Valuation dataset.

---

## Data

The [Real Estate Valuation dataset](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set) from the UCI Machine Learning Repository: **414 house sales** in Sindian District, New Taipei City, Taiwan, with no missing values.

| Variable | Meaning |
|---|---|
| `date` | Transaction date (e.g. 2013.250 = March 2013) |
| `age` | House age (years) |
| `dist` | Distance to the nearest MRT (metro) station (meters) |
| `stores` | Number of convenience stores within walking distance |
| `lat`, `lon` | Latitude and longitude |
| `price` | **Target:** house price per unit area |

---

## Approach

**1. Explore the data first.** What I found decided how I built the models:

| What I saw | What I did |
|---|---|
| Distance to the MRT is heavily right-skewed | Used `log(dist)` |
| Price vs. age has a U shape | Added an `age²` term |
| Distance, stores, lat and lon are strongly correlated | Tried ridge and lasso |
| Location effects are curved | Tried flexible models (GAM, random forest, boosting) |

**2. Compare 10 models**, adding one idea at a time:

1. Simple linear regression (`price ~ dist`), the baseline
2. Multiple linear regression (all predictors)
3. Multiple linear regression with `log(dist)`
4. Model 3 + `age²`
5. Model 4 fit to `log(price)`
6. Ridge regression
7. Lasso
8. GAM (smoothing splines)
9. Random forest
10. Gradient boosting (gbm)

**3. Estimate test error with cross-validation.** Each model was scored with **LOOCV, 5-fold and 10-fold CV**, all on the **same folds**, so the comparison is fair. Tuning (the lambda for ridge and lasso) was done only inside each training fold, so test houses never influenced the fit.

---

## Results

| Model | LOOCV MSE | 5-fold MSE | 10-fold MSE | 10-fold RMSE |
|---|---|---|---|---|
| **Random forest** | **51.32** | **51.21** | **52.66** | **7.26** |
| Boosting (gbm) | 54.42 | 52.99 | 56.66 | 7.53 |
| GAM | 59.95 | 60.38 | 60.51 | 7.78 |
| Linear, log(price) | 62.97 | 62.11 | 63.72 | 7.98 |
| Linear + log(dist) + age² | 63.44 | 62.93 | 64.00 | 8.00 |
| Lasso | 63.46 | 62.92 | 64.01 | 8.00 |
| Ridge | 65.59 | 64.90 | 65.98 | 8.12 |
| Linear + log(dist) | 66.60 | 66.20 | 67.06 | 8.19 |
| Multiple linear regression | 79.89 | 78.66 | 79.95 | 8.94 |
| Simple linear regression | 101.82 | 101.25 | 101.55 | 10.08 |

![Model comparison](cv_bar.png)

---

## Key findings

- **Random forest had the lowest test error**, with about **18% lower MSE** than the best linear model. It captures interactions between features that additive models miss.
- **Understanding the data mattered most.** A log transform and one squared term cut the linear model's error from 79.9 to 64.0, more than switching to ridge or lasso did.
- **Ridge and lasso did not help.** With only 7 features and 414 observations, the linear model had little variance to reduce.
- **Location drives price.** Distance to the MRT, latitude and house age were the most important predictors.
- **All three CV methods agreed** on the ranking. 5-fold and 10-fold gave the same conclusion as LOOCV at a fraction of the cost.

![Random forest variable importance](rf_importance.png)

---

## Files

| File | Contents |
|---|---|
| `real_estate_project.R` | Full R code: cleaning, exploration, CV, all 10 models |
| `Real estate valuation data set.xlsx` | The dataset (from the UCI Machine Learning Repository) |
| `Real_Estate_Analysis.pdf` / `.docx` | Written analysis and conclusions |
| `cv_bar.png`, `gam_curves.png`, `rf_importance.png` | Plots used in the report |

## How to run

1. Download or clone this repository. The dataset is already included, in the same folder as the script.
2. Install the packages once:
   ```r
   install.packages(c("readxl", "glmnet", "gam", "randomForest", "gbm"))
   ```
3. In RStudio: **Session → Set Working Directory → To Source File Location**, then run the whole script (**Ctrl + Alt + R**). It takes about 5 to 10 minutes because of LOOCV.

Random forest and boosting involve randomness, so their numbers may differ slightly from run to run.

---

## Reference

Yeh, I. C., & Hsu, T. K. (2018). Building real estate valuation models with comparative approach through case-based reasoning. *Applied Soft Computing*, 65, 260–271.

## Author

**Aiza Naeem** · M.S. Data Science, University at Buffalo
