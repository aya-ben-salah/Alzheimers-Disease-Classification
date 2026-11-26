# Alzheimer's Disease Classification Using Machine Learning

## Table of Contents

1. [Project Objective](#1-project-objective)
2. [Dataset](#2-dataset)
3. [Pipeline Overview](#3-pipeline-overview)
4. [Notebook Structure](#4-notebook-structure)
5. [Exploratory Data Analysis (EDA)](#5-exploratory-data-analysis-eda)
6. [Data Preparation and Design Decisions](#6-data-preparation-and-design-decisions)
7. [Model Development](#7-model-development)
8. [Evaluation Metrics](#8-evaluation-metrics)
9. [Results Before and After Balancing](#9-results-before-and-after-balancing)
10. [Hyperparameter Tuning](#10-hyperparameter-tuning)
11. [Explainability](#11-explainability)
12. [Key Decisions and How to Defend Them](#12-key-decisions-and-how-to-defend-them)
13. [Conclusion](#13-conclusion)

---

## 1. Project Objective

Build and compare Machine Learning classifiers that predict `Diagnosis`, and understand why they make their predictions. Concretely:

- Understand and analyze the dataset.
- Prepare the data without information leakage.
- Develop and compare six algorithms.
- Handle class imbalance.
- Tune hyperparameters.
- Evaluate with several metrics.
- Explain the model with feature importance, permutation importance and SHAP.

---

## 2. Dataset

| Item | Value |
|---|---|
| Rows | 2,149 patients |
| Columns | 35 (including `PatientID` and `Diagnosis`) |
| Target | `Diagnosis` (0 / 1) |
| Class 0 (no diagnosis) | 1,389 (64.63%) |
| Class 1 (Alzheimer's) | 760 (35.37%) |
| Missing values | None |
| Duplicate rows | 0 (0.0%) |

### Selected Features (15)

| Group | Features |
|---|---|
| Demographic | `Age`, `EducationLevel` |
| Medical history | `FamilyHistoryAlzheimers`, `Diabetes`, `Hypertension`, `CardiovascularDisease` |
| Lifestyle / body | `PhysicalActivity`, `SleepQuality`, `BMI` |
| Cognitive / functional | `MMSE`, `FunctionalAssessment`, `MemoryComplaints`, `ADL`, `BehavioralProblems`, `Forgetfulness` |

`PatientID` is an identifier and is not used as a feature.

---

## 3. Pipeline Overview

```text
Raw CSV
  |
  ├─ EDA (structure, missing values, duplicates, target, distributions, correlation, IQR outliers)
  |
  ├─ Select 15 features + target
  |
  ├─ Stratified split 80 / 20
  |          |
  |          ├──────────────► TEST SET (430) — untouched until final evaluation
  |          |
  |          ▼
  |       TRAIN SET (1,719)
  |          |
  |          ├─ 5-fold Stratified Cross-Validation
  |          |     Inside each fold: SMOTENC → StandardScaler (if needed) → model
  |          |
  |          ├─ GridSearchCV (RF, Logistic Regression, KNN), refit on F1
  |          |
  |          └─ Final model refit on the whole training set
  |
  └─ Final evaluation on test set + permutation importance + SHAP
```

---

## 4. Notebook Structure

| Section | Content |
|---|---|
| 1. Data Understanding and EDA | Loading, types, statistics, missing values, duplicates, target distribution, feature distributions, correlation, IQR outliers |
| 2. Data Preparation | Feature/target selection, categorical identification, SMOTENC pipeline factory, stratified 80/20 split |
| 3. Model Development | Logistic Regression, KNN, Decision Tree, Random Forest, LinearSVC and Gaussian Naive Bayes — each before and after SMOTENC |
| 4. Model Evaluation and Comparison | Confusion matrices, metric tables, CV-based selection, leakage check |
| 5. Hyperparameter Tuning and Explainability | GridSearchCV, feature importance, permutation importance and SHAP |

---

## 5. Exploratory Data Analysis (EDA)

### Findings

- Data quality is clean: no missing values, no duplicates, and the IQR rule flags 0 potential outliers for all 14 numeric features checked.
- Mild class imbalance: 64.6% vs 35.4%. This is imbalanced but not extreme, which matters for the SMOTENC decision.
- Strongest linear relationships with `Diagnosis`:

| Feature | Correlation with `Diagnosis` |
|---|---|
| `FunctionalAssessment` | -0.365 |
| `ADL` | -0.332 |
| `MemoryComplaints` | +0.307 |
| `MMSE` | -0.237 |
| `BehavioralProblems` | +0.224 |

- Classic risk factors are weak in this dataset: `Age` (-0.005), `FamilyHistoryAlzheimers` (-0.033), `Diabetes` (-0.032), `Hypertension` (+0.035), `CardiovascularDisease` (+0.031). This is unusual for real clinical data, so the dataset's origin should be checked in its documentation before drawing any medical conclusion.

### Decisions

- Outliers are observed, not removed. None were found, and removing values would change the original data.
- Correlation is used only to explore relationships. It detects linear associations and does not establish causation.

---

## 6. Data Preparation and Design Decisions

### 6.1 Feature and Target Selection

15 features were selected. The cognitive and functional variables (`MMSE`, `FunctionalAssessment`, `ADL`, `MemoryComplaints`, `BehavioralProblems`, `Forgetfulness`) are the strongest signals, but they are also very close to the diagnosis itself.

If the objective were early prediction, any variable recorded at or after diagnosis would have to be excluded.

### 6.2 Categorical Features for SMOTENC

Treated as categorical:

`FamilyHistoryAlzheimers`, `Diabetes`, `Hypertension`, `CardiovascularDisease`, `MemoryComplaints`, `BehavioralProblems`, `Forgetfulness`, `EducationLevel`.

Their column indices in `X` are `[2, 3, 4, 5, 11, 13, 14, 1]`.

Why? SMOTENC needs to know which columns are categorical. This prevents it from creating meaningless values such as `Diabetes = 0.37`.

### 6.3 Train/Test Split

- 80% training / 20% testing, `stratify=y`, fixed random state.
- Training: 1,719 rows (1,111 class 0 / 608 class 1).
- Testing: 430 rows (278 class 0 / 152 class 1).
- The split happens before any resampling or scaling, so the test set never influences training.
- `stratify=y` maintains approximately the same class proportions in both sets.

### 6.4 SMOTENC Instead of Ordinary SMOTE

Ordinary SMOTE interpolates between neighbors and assumes all features are continuous.

Here, 8 of 15 features are binary or ordinal categories, so ordinary SMOTE could generate meaningless category values.

SMOTENC (SMOTE for Nominal and Continuous) handles categorical and continuous features separately.

### 6.5 Resampling Inside the Pipeline

SMOTENC is placed inside an `imblearn` Pipeline:

- During cross-validation, it is applied only to the training part of each fold.
- Validation folds and the test set are never resampled.
- This prevents information leakage from validation into training.

### 6.6 Scaler Placed After SMOTENC

For scale-sensitive models, the order is:

`SMOTENC → StandardScaler → Model`

SMOTENC therefore sees the original categorical values. Scaling first would transform them into non-integer values and interfere with categorical handling.

### 6.7 Which Models Get a Scaler?

| Model | Scaler | Reason |
|---|---|---|
| Logistic Regression | Yes | Regularization and optimization depend on feature scale |
| KNN | Yes | Distance-based; features with large ranges could dominate |
| LinearSVC | Yes | Margin optimization depends on scale |
| Gaussian Naive Bayes | Yes | Not strictly required, but kept for a uniform pipeline |
| Decision Tree | No | Splits on thresholds and is generally invariant to scaling |
| Random Forest | No | Same reason |

### 6.8 Cross-Validation

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` is applied to the training set only.

Each fold maintains the class proportions. Cross-validation estimates generalization without using the test set and reports both the mean and standard deviation to evaluate stability.

---

## 7. Model Development

All models are evaluated before balancing (without SMOTENC) and after balancing (with SMOTENC in the pipeline).

| # | Model | Configuration | Why this model |
|---|---|---|---|
| 1 | Logistic Regression | `max_iter=2000`, `random_state=42` | Simple, interpretable linear baseline |
| 2 | KNN | `n_neighbors=5` | Distance-based, non-parametric model |
| 3 | Decision Tree | `random_state=42` | Interpretable rules and comparison of overfitting |
| 4 | Random Forest | `n_estimators=100`, `random_state=42` | Ensemble of trees, effective on tabular data |
| 5 | LinearSVC | `random_state=42`, `dual="auto"`, `max_iter=5000` | Maximum-margin linear classifier |
| 6 | Gaussian Naive Bayes | Default parameters | Fast probabilistic baseline |

Notes:

- `random_state=42` ensures reproducibility.
- LinearSVC has no `predict_proba`, so ROC-AUC and PR-AUC use `decision_function` scores.
- In the original run, LinearSVC also had `class_weight="balanced"`. It was removed in the final notebook.

### Cross-validated Recall (Mean, Original Run)

| Model | Before balancing | After SMOTENC |
|---|---:|---:|
| Logistic Regression | 0.753 | 0.824 |
| KNN | 0.679 | 0.757 |
| Decision Tree | 0.863 | 0.863 |
| Random Forest | 0.898 | 0.875 |
| LinearSVC | 0.837 | 0.824 |
| Gaussian NB | 0.694 | 0.738 |

Standard deviations range from approximately 0.015 to 0.052.

---

## 8. Evaluation Metrics

| Metric | Meaning | Why it is used |
|---|---|---|
| Accuracy | Share of all correct predictions | Easy to understand, but can be misleading with imbalance |
| Precision | Among predicted positives, the proportion that are truly positive | Measures false alarms |
| Recall (Sensitivity) | Among actual positives, the proportion correctly identified | Measures missed positive cases |
| F1-score | Harmonic mean of Precision and Recall | Balances both metrics |
| ROC-AUC | Ranking quality across different thresholds | Threshold-independent comparison |
| PR-AUC | Area under the Precision-Recall curve | Useful when the positive class is the minority |
| Confusion Matrix | TN, FP, FN, TP counts | Shows the types of prediction errors |
| Classification Report | Per-class precision, recall and F1 | Provides a detailed class-level evaluation |

### Why F1 as the Optimization Metric?

- With a 35% positive class, accuracy can look good while the minority class is poorly classified.
- F1 balances false positives and false negatives.
- In a screening context, missing a patient (false negative) is usually more serious than a false alarm. Therefore, Recall deserves particular attention.

F1 is a reasonable compromise, and Recall is reported alongside it.

---

## 9. Results Before and After Balancing

Important: The following numbers come from the original notebook run on the held-out test set (430 patients).

The final notebook changes LinearSVC (`class_weight` removed) and the Logistic Regression grid (`solver` added). Therefore, these results should be refreshed by running the complete notebook again.

### Test-Set Metrics

| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Before | 0.8256 | 0.7550 | 0.7500 | 0.7525 | 0.8892 | 0.8333 |
| Logistic Regression | After SMOTENC | 0.8070 | 0.6885 | 0.8289 | 0.7522 | 0.8840 | 0.8236 |
| KNN | Before | 0.8140 | 0.7571 | 0.6974 | 0.7260 | 0.8521 | — |
| KNN | After SMOTENC | 0.7628 | 0.6374 | 0.7632 | 0.6946 | 0.8243 | 0.7008 |
| Decision Tree | Before | 0.9000 | 0.8609 | 0.8553 | 0.8581 | 0.8899 | 0.7875 |
| Decision Tree | After SMOTENC | 0.8767 | 0.7861 | 0.8947 | 0.8369 | 0.8808 | 0.7406 |
| Random Forest | Before | 0.9512 | 0.9456 | 0.9145 | 0.9298 | 0.9409 | 0.9301 |
| Random Forest | After SMOTENC | 0.9442 | 0.9267 | 0.9145 | 0.9205 | 0.9427 | 0.9236 |
| LinearSVC* | Before | 0.8047 | 0.6789 | 0.8487 | 0.7544 | 0.8860 | — |
| LinearSVC* | After SMOTENC | 0.8093 | 0.6902 | 0.8355 | 0.7560 | 0.8838 | 0.8231 |
| Gaussian NB | Before | 0.7721 | 0.6688 | 0.7039 | 0.6859 | 0.8604 | 0.7790 |
| Gaussian NB | After SMOTENC | 0.7442 | 0.6180 | 0.7237 | 0.6667 | 0.8283 | 0.7611 |

*LinearSVC used `class_weight="balanced"` in the original run, so its "Before" version was not truly unbalanced.*

### Analysis

1. Random Forest is clearly the best model, with F1 around 0.92–0.93 and accuracy around 0.94–0.95, ahead of the other models.
2. SMOTENC did not improve F1 for any model. It mainly increased Recall while reducing Precision.
3. The class imbalance is relatively mild (35% minority class), and most models already separate the classes reasonably well.
4. Decision Tree performs worse than Random Forest on PR-AUC. A single deep tree can memorize training data, while averaging multiple trees reduces variance.
5. The test set contains 430 patients, including 152 positive cases. One patient represents approximately 0.66 percentage points of Recall. Small differences between models should therefore be interpreted cautiously.

### Random Forest Confusion Matrices (Test Set)

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Before — Actual 0 | 270 | 8 |
| Before — Actual 1 | 13 | 139 |
| After SMOTENC — Actual 0 | 267 | 11 |
| After SMOTENC — Actual 1 | 13 | 139 |

---

## 10. Hyperparameter Tuning

### 10.1 Parameters vs Hyperparameters

| | Parameters | Hyperparameters |
|---|---|---|
| Set by | Learned during training | Chosen before training |
| Examples | Logistic Regression coefficients, tree split thresholds | `C`, `n_neighbors`, `max_depth` |

### 10.2 Why Tune These Three Models?

Random Forest, Logistic Regression and KNN were selected because they represent three different model families:

- Random Forest: ensemble of decision trees.
- Logistic Regression: linear classification.
- KNN: distance-based classification.

Decision Tree, LinearSVC and Naive Bayes were not tuned.

### 10.3 GridSearchCV Arguments

| Argument | Value | Meaning |
|---|---|---|
| `estimator` | SMOTENC pipeline | Complete workflow to optimize |
| `param_grid` | Dictionary of candidate values | Combinations of hyperparameters to test |
| `scoring` | `cv_scoring` | Metrics calculated for each combination |
| `refit` | `"f1"` | Metric used to select the best combination |
| `cv` | StratifiedKFold with 5 folds | Cross-validation strategy |
| `n_jobs` | `-1` | Uses available CPU cores |
| `verbose` | `1` | Displays progress messages |
| `return_train_score` | `True` | Records training scores to help detect overfitting |

### 10.4 How Combinations Are Counted

Total combinations = product of the number of values for each hyperparameter.

Total fits = combinations × number of folds.

| Model | Grid | Combinations | Fits |
|---|---|---:|---:|
| Random Forest | 3 × 3 × 2 × 2 | 36 | 180 |
| Logistic Regression (original) | 5 × 2 | 10 | 50 |
| Logistic Regression (final) | 5 × 2 × 2 | 20 | 100 |
| KNN | 5 × 2 × 2 | 20 | 100 |

### 10.5 What Each Hyperparameter Does

Random Forest:

| Hyperparameter | Meaning | Effect |
|---|---|---|
| `n_estimators` | Number of trees | More trees generally improve stability but increase computation |
| `max_depth` | Maximum tree depth | Shallow trees risk underfitting; deep trees risk overfitting |
| `min_samples_split` | Minimum samples required to split a node | Larger values produce simpler trees |
| `min_samples_leaf` | Minimum samples in a leaf | Larger values can reduce overfitting |

Logistic Regression:

| Hyperparameter | Meaning | Effect |
|---|---|---|
| `C` | Inverse of regularization strength | Small values mean stronger regularization |
| `penalty` | Regularization type | L1 can eliminate coefficients; L2 reduces their magnitude |
| `solver` | Optimization algorithm | Determines how the model finds its coefficients |
| `max_iter` | Maximum optimizer iterations | Helps ensure convergence |

KNN:

| Hyperparameter | Meaning | Effect |
|---|---|---|
| `n_neighbors` | Number of neighbors | Small values are more sensitive to noise |
| `weights` | Voting strategy | `uniform` gives equal votes; `distance` gives more weight to closer neighbors |
| `p` | Minkowski distance power | 1 = Manhattan, 2 = Euclidean |

### 10.6 How Cross-Validation Works Inside GridSearchCV

For each hyperparameter combination:

1. Split the training set into 5 stratified folds.
2. Train on 4 folds and validate on the remaining fold.
3. Apply SMOTENC and scaling only to the training portion.
4. Calculate the validation metrics.
5. Repeat for all 5 folds.
6. Calculate the mean and standard deviation of the scores.

The combination with the highest mean F1 is selected using `refit="f1"`.

### 10.7 best_params_, best_score_ and best_estimator_

| Attribute | Meaning |
|---|---|
| `best_params_` | Best hyperparameter combination |
| `best_score_` | Mean cross-validated F1 of the selected combination |
| `best_estimator_` | Best pipeline refitted on the entire training set |

After the search, the selected configuration is trained again using all 1,719 training observations. The test set remains untouched.

### 10.8 Tuning Results (Original Run)

| Model | Best hyperparameters | Best CV F1 |
|---|---|---:|
| Random Forest | `n_estimators=200`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=1` | 0.9106 |
| Logistic Regression | `C=0.1`, `penalty=l1`, `solver=liblinear` | 0.7639 |
| KNN | `n_neighbors=9`, `weights=distance`, `p=1` | 0.7095 |

Test-set metrics before and after tuning:

| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | Before | 0.9442 | 0.9267 | 0.9145 | 0.9205 | 0.9427 |
| Random Forest | After | 0.9512 | 0.9338 | 0.9276 | 0.9307 | 0.9401 |
| Logistic Regression | Before | 0.8070 | 0.6885 | 0.8289 | 0.7522 | 0.8840 |
| Logistic Regression | After | 0.8047 | 0.6789 | 0.8487 | 0.7544 | 0.8869 |
| KNN | Before | 0.7628 | 0.6374 | 0.7632 | 0.6946 | 0.8243 |
| KNN | After | 0.7721 | 0.6452 | 0.7895 | 0.7101 | 0.8527 |

Random Forest test PR-AUC decreased from 0.9236 to 0.9158. Its confusion matrix after tuning is `[[268, 10], [11, 141]]`.

### 10.9 Interpretation

- Tuning gains are relatively small.
- Random Forest F1 increased by approximately 0.010.
- Logistic Regression F1 increased by approximately 0.002.
- KNN F1 increased by approximately 0.016.
- Random Forest ROC-AUC decreased slightly after tuning.
- The selected Random Forest parameters should be examined alongside the training and validation scores to check for overfitting.
- KNN selected `n_neighbors=9`, which is inside the tested range but close to its upper limit.

### 10.10 Comparing Initial and Optimized Models

1. Use the same cross-validation protocol for both models.
2. Compare the mean F1 scores.
3. Check the standard deviation across folds.
4. Examine the training/validation gap.
5. Report the final test-set performance only after model selection.

The `best_score_` can be slightly optimistic because it is the maximum among several combinations tested on the same folds. Nested cross-validation can reduce this selection bias.

### 10.11 Why the Test Set Must Remain Independent

If the test set influences model selection, hyperparameter tuning or feature selection, its results no longer provide an independent estimate of performance on unseen data.

That is why GridSearchCV uses only the training data.

### 10.12 GridSearchCV vs RandomizedSearchCV

| | GridSearchCV | RandomizedSearchCV |
|---|---|---|
| Strategy | Tests all combinations | Tests a random sample |
| Cost | Depends on grid size | Controlled by `n_iter` |
| Best for | Small hyperparameter grids | Large grids or continuous ranges |

---

## 11. Explainability

### 11.1 Random Forest Impurity-Based Importance

This method measures how much each feature reduces impurity (Gini) across all decision trees.

Top features:

| Feature | Importance |
|---|---:|
| `FunctionalAssessment` | 0.251 |
| `ADL` | 0.212 |
| `MMSE` | 0.160 |
| `MemoryComplaints` | 0.085 |
| `SleepQuality` | 0.053 |
| `BMI` | 0.052 |

One limitation is that impurity-based importance can favor continuous features with many possible split points.

### 11.2 Permutation Importance

Permutation importance measures how much model performance decreases when the values of one feature are randomly shuffled on the test set.

A large decrease in F1 indicates that the model depends strongly on that feature.

| Feature | Importance (Mean ± Std) |
|---|---|
| `FunctionalAssessment` | 0.2444 ± 0.0187 |
| `ADL` | 0.2125 ± 0.0236 |
| `MMSE` | 0.1920 ± 0.0224 |
| `MemoryComplaints` | 0.1330 ± 0.0140 |
| `BehavioralProblems` | 0.1137 ± 0.0117 |
| All other features | Approximately 0 |

Key observations:

- Five features carry most of the model's predictive information: `FunctionalAssessment`, `ADL`, `MMSE`, `MemoryComplaints` and `BehavioralProblems`.
- `Age`, `BMI`, `SleepQuality`, `Diabetes`, `Hypertension`, `CardiovascularDisease` and `FamilyHistoryAlzheimers` contribute very little once the other features are present.
- Values close to zero indicate no measurable contribution.
- Correlated features can affect permutation importance because the model may use another feature containing similar information.

### 11.3 SHAP

SHAP (SHapley Additive Explanations) assigns each feature a contribution to an individual prediction, based on Shapley values from game theory.

It is computed using `TreeExplainer` on the optimized Random Forest, with a random sample of 100 test patients, for the positive class (class 1).

| Plot | Level | What it shows |
|---|---|---|
| Summary (Beeswarm) | Global | Feature importance and direction of influence |
| Bar Plot | Global | Mean absolute SHAP value per feature |
| Waterfall | Local | How a prediction is built from the base value |
| Force Plot | Local | Features pushing the prediction higher or lower |

Example of a local explanation:

A test patient (index 691) with:

- `MMSE = 24.06`
- `FunctionalAssessment = 9.17`
- `MemoryComplaints = 1`
- `ADL = 1.87`

was predicted as class 0, with a probability of class 1 equal to 0.3288.

The final notebook also includes a table ranking features according to their mean absolute SHAP values.

### 11.4 Feature Importance vs SHAP

| | Impurity Importance | Permutation Importance | SHAP |
|---|---|---|---|
| Scope | Global | Global | Global and local |
| Direction of effect | No | No | Yes |
| Computed on | Training data | Test data | Selected sample |
| Main limitation | Bias toward continuous features | Affected by correlated features | Computational cost and interpretation |

---

## 12. Key Decisions and How to Defend Them

| Decision | Justification | Limitation |
|---|---|---|
| Six models | Cover different algorithm families | No neural network or gradient boosting |
| 15 features | Include demographic, medical, lifestyle and cognitive information | Some features are close to the diagnosis |
| Stratified 80/20 split | Prevents leakage and preserves class ratios | Single train/test split |
| SMOTENC instead of SMOTE | Handles categorical and continuous features | Did not improve F1 in this project |
| SMOTENC inside the pipeline | Applied only to training folds | — |
| Scaler for LR, KNN, SVC and NB | Accounts for feature-scale sensitivity | — |
| 5-fold stratified CV | Provides a more stable performance estimate | Results still vary between folds |
| F1 for refit | Balances Precision and Recall | Recall may be more important in screening |
| GridSearchCV | Exhaustive search is affordable for small grids | More expensive for large grids |
| Random Forest as final model | Best overall performance in the reported results | Less interpretable than a single tree |
| Permutation importance and SHAP | Provide complementary global and local explanations | Correlated features can complicate interpretation |

---

## 13. Conclusion

In this project, I developed a complete Machine Learning workflow to classify the current Alzheimer's diagnosis (0 or 1) of 2,149 patients using 15 demographic, medical, cognitive and functional features.

The work included exploratory data analysis, data preparation, model development, evaluation, hyperparameter tuning and explainability.

Six algorithms were compared: Logistic Regression, KNN, Decision Tree, Random Forest, LinearSVC and Gaussian Naive Bayes. Each model was evaluated before and after applying SMOTENC.

A stratified train/test split, 5-fold stratified cross-validation and an `imblearn` pipeline were used to prevent information leakage. Random Forest, Logistic Regression and KNN were then optimized using GridSearchCV with F1-score as the selection metric.

Finally, model interpretability was investigated using impurity-based feature importance, permutation importance and SHAP.

### Main Findings

- Random Forest achieved the best performance, with an F1-score of approximately 0.92–0.93 and accuracy of approximately 0.94–0.95 on the test set.
- SMOTENC did not improve the F1-score of any model. It mainly increased Recall while reducing Precision.
- Hyperparameter tuning produced relatively small improvements.
- Five features had the strongest influence on predictions: `FunctionalAssessment`, `ADL`, `MMSE`, `MemoryComplaints` and `BehavioralProblems`.
- Demographic and lifestyle variables such as `Age`, `BMI` and `SleepQuality` contributed very little once the other features were included.

### What I Learned

This project helped me understand the importance of data preparation, avoiding information leakage, selecting appropriate evaluation metrics and comparing models using a consistent methodology.

It also showed me that achieving high accuracy is not enough: understanding why a model makes a particular prediction is equally important, especially in healthcare-related applications.



### Personal project developed by Aya Ben Salah, focused on Alzheimer's Disease Classification using Machine Learning.