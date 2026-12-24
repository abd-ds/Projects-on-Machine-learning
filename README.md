# Projects on Machine Learning 📈

> 🚧 **Work in progress.** The comparison script is ready; notebooks are next. See the roadmap below.

End-to-end **regression** and **classification** examples using classical ML: Random Forest, XGBoost, CatBoost, KNN and simple baselines.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

## 🗂️ Structure

```
Projects-on-Machine-learning/
├── notebooks/           # planned: one notebook per dataset
├── scripts/             # reusable train / evaluate scripts
├── reports/             # results tables (plots are created by the script)
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

**Regression**
- [x] Baseline (mean / linear regression) vs Random Forest vs XGBoost vs CatBoost
- [x] Metrics: RMSE, MAE, R²

**Classification**
- [x] Baseline vs KNN vs Random Forest vs XGBoost vs CatBoost
- [x] Metrics: accuracy, F1, ROC-AUC, confusion matrix

**Across both**
- [x] Hyperparameter tuning (GridSearch / Optuna)
- [x] SHAP explainability
- [x] Reusable training scripts in `scripts/`
- [ ] Minimal FastAPI demo (see also [ml-model-serving-api](https://github.com/abd-ds/ml-model-serving-api))
- [ ] Walkthrough notebooks

## ⚡ Quick start

```bash
pip install -r requirements.txt
python scripts/compare_models.py regression
python scripts/compare_models.py classification
```

## 📊 Results

KNN and the tree models are tuned with Optuna (15 trials each, 5-fold CV on the training data). The other columns are scores on a 20% held-out test set. Both datasets ship with scikit-learn.

### Regression: diabetes progression

CV score is RMSE (lower is better).

| Model | CV score | RMSE | MAE | R2 |
|---|---|---|---|---|
| Dummy | 77.982 | 73.222 | 64.006 | -0.012 |
| Linear | 55.972 | 53.853 | 42.794 | 0.453 |
| KNN | 58.625 | 54.406 | 44.735 | 0.441 |
| Random Forest | 57.78 | 52.33 | 42.214 | 0.483 |
| XGBoost | 57.17 | 51.719 | 41.857 | 0.495 |
| CatBoost | 57.161 | 51.73 | 41.523 | 0.495 |

Linear regression has the best CV score, and the tuned models gain only about 2 RMSE points on the test set. With 442 rows, that gap is small.

### Classification: breast cancer

CV score is ROC-AUC (higher is better). Malignant is the positive class.

| Model | CV score | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Dummy | 0.5 | 0.632 | 0.0 | 0.5 |
| Linear | 0.995 | 0.965 | 0.951 | 0.996 |
| KNN | 0.991 | 0.947 | 0.923 | 0.995 |
| Random Forest | 0.99 | 0.965 | 0.95 | 0.995 |
| XGBoost | 0.993 | 0.974 | 0.963 | 0.993 |
| CatBoost | 0.993 | 0.974 | 0.963 | 0.999 |

Logistic regression again has the best CV score, so boosting adds little on this dataset.

Confusion matrix for logistic regression on the test set:

| | Predicted benign | Predicted malignant |
|---|---|---|
| **Benign** | 71 | 1 |
| **Malignant** | 3 | 39 |

### SHAP

SHAP values for the XGBoost models rank BMI, `s5` and blood pressure highest for diabetes progression, and concave points and texture highest for breast cancer. Running the script saves the SHAP plots and the confusion matrix to `reports/`.
