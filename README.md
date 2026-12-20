# Task 5: Decision Trees and Random Forest

**Elevate Labs AI & ML Internship**  
**Project:** Heart Disease Prediction (Binary Classification)

## Overview

This project builds and evaluates two tree-based machine learning models — a Decision Tree Classifier and a Random Forest Classifier — to predict whether heart disease is present or absent.

The notebook explores how Decision Tree depth affects overfitting, uses 5-fold stratified cross-validation to select a tree depth, compares the selected Decision Tree with a full-depth tree and a Random Forest, visualises the tree, and examines Random Forest feature importances.

> **Disclaimer:** This is an educational machine-learning exercise, not a medical diagnostic tool. Model predictions must not be used for clinical decisions.

## Objectives

- Load and explore the UCI Heart Disease (Statlog) dataset.
- Prepare the features and binary target for classification.
- Train and visualise a Decision Tree model.
- Study underfitting and overfitting by varying `max_depth`.
- Use stratified 5-fold cross-validation to select a Decision Tree depth.
- Train a Random Forest and compare its performance with Decision Trees.
- Evaluate models using accuracy, confusion matrices, precision, recall, F1-score, and classification reports.
- Identify influential input features using Random Forest feature importance.

## Dataset

- **Dataset:** UCI Heart Disease (Statlog heart, via OpenML)
- **File expected by the notebook:** `data/heart_disease.csv`
- **Rows:** 270 patients
- **Input features:** 13 clinical attributes
- **Target:** Binary heart disease outcome
  - `0` — No heart disease
  - `1` — Heart disease present

The notebook expects a CSV containing 13 feature columns and a `target` column. It searches several common locations, including `data/heart_disease.csv`, the notebook's current directory, and common Google Colab paths.

**Important:** The notebook file alone does not contain the CSV dataset. Add the dataset to the repository in the `data/` folder (or update the notebook's dataset path) before running it.

## Technologies and Libraries

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

The executed notebook recorded Pandas `2.3.3` and Scikit-learn `1.8.0`.

## Workflow

1. **Load the data:** Read `heart_disease.csv` using Pandas.
2. **Explore the dataset:** Inspect data types, class distribution, and missing values.
3. **Prepare features and target:** Separate the 13 input features from the target and ensure the target is binary.
4. **Split the data:** Use a stratified 75:25 train-test split with `random_state=42`.
5. **Preprocess the features:** Use a Scikit-learn `ColumnTransformer` and pipelines:
   - Numeric features: median imputation.
   - Categorical features: most-frequent imputation followed by one-hot encoding.
6. **Train a Decision Tree:** Use entropy as the split criterion and limit the initial tree to depth 3. Visualise it with `plot_tree` and inspect its rules with `export_text`.
7. **Study tree depth:** Train trees with depths 1 through 15 and compare training, test, and stratified 5-fold cross-validation accuracy.
8. **Train a Random Forest:** Use 300 trees, `min_samples_leaf=2`, and `random_state=42`.
9. **Evaluate and compare:** Generate confusion matrices and classification reports, and save the model comparison table as `model_comparison.csv`.
10. **Interpret feature importance:** Rank the features using the Random Forest's impurity-based feature importances.

## Model Configuration

| Model | Configuration |
|---|---|
| Initial Decision Tree | `criterion="entropy"`, `max_depth=3`, `random_state=42` |
| Depth search | `max_depth` from 1 to 15; stratified 5-fold cross-validation |
| Selected Decision Tree | `criterion="entropy"`, `max_depth=6`, `random_state=42` |
| Full-depth Decision Tree | `criterion="entropy"`, `max_depth=None`, `random_state=42` |
| Random Forest | `n_estimators=300`, `max_depth=None`, `min_samples_leaf=2`, `random_state=42`, `n_jobs=-1` |

## Results

The following values are from the outputs saved in the supplied notebook.

### Model comparison

| Model | Test Accuracy | 5-Fold CV Accuracy |
|---|---:|---:|
| Decision Tree (full depth) | 0.7353 (73.53%) | 0.7372 (73.72%) |
| Decision Tree (depth = 6) | 0.6912 (69.12%) | 0.7671 (76.71%) |
| Random Forest (300 trees) | **0.8382 (83.82%)** | **0.8116 (81.16%)** |

The depth-3 Decision Tree recorded a test accuracy of **0.8088 (80.88%)**. The best depth according to 5-fold cross-validation was **6**, with a CV accuracy of **0.7671**.

### Random Forest classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No disease | 0.865 | 0.842 | 0.853 | 38 |
| Disease | 0.806 | 0.833 | 0.820 | 30 |
| **Overall accuracy** |  |  | **0.838** | **68** |

### Selected Decision Tree classification report (depth = 6)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No disease | 0.743 | 0.684 | 0.712 | 38 |
| Disease | 0.636 | 0.700 | 0.667 | 30 |
| **Overall accuracy** |  |  | **0.691** | **68** |

In this notebook run, the Random Forest achieved the highest test accuracy and cross-validation accuracy among the compared models.

## Key Observations

- A shallow Decision Tree is easier to interpret, but limiting its depth too much can cause underfitting.
- As tree depth increases, training accuracy can rise substantially. A full-depth tree reached 100% training accuracy in the depth experiment, while its test accuracy was lower — a sign of overfitting.
- Cross-validation selected depth 6 for the single-tree model, although its test accuracy on this split was lower than that of the depth-3 tree.
- The Random Forest performed better than the compared single-tree models in this notebook run. Combining many trees using bootstrap sampling and random feature subsets can reduce the variance of an individual tree.
- The leading impurity-based feature importances in this run included `thal_3`, `oldpeak`, `number_of_major_vessels_0`, `chest_4`, and `maximum_heart_rate_achieved`.
- Feature importance indicates how the fitted model used features; it does not establish medical causation.

## Project Structure

The following is a suggested repository layout. Include the dataset folder and any generated output files when adding them to GitHub.

```text
Task5_Decision_Trees_RandomForest/
│
├── Task5_Decision_Trees_RandomForest.ipynb
├── data/
│   └── heart_disease.csv
├── model_comparison.csv       # generated when the notebook runs
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd Task5_Decision_Trees_RandomForest
```

### 2. Install the required libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Add the dataset

Place `heart_disease.csv` inside the `data/` directory:

```text
data/heart_disease.csv
```

### 4. Start Jupyter Notebook

```bash
jupyter notebook
```

Open `Task5_Decision_Trees_RandomForest.ipynb` and run the cells in order.

The notebook creates `model_comparison.csv` when the model comparison section is executed.

## Evaluation Metrics

- **Accuracy:** Proportion of all predictions that are correct.
- **Precision:** Proportion of predicted positive cases that are actually positive.
- **Recall:** Proportion of actual positive cases correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion matrix:** Shows correct and incorrect predictions for each class.
- **Cross-validation accuracy:** Estimates model performance across multiple stratified training folds.

## Conclusion

This project demonstrates Decision Tree and Random Forest classification using a heart disease dataset. It investigates the effect of tree depth on generalisation, uses stratified cross-validation to select a depth, and compares individual trees with an ensemble model. In the recorded run, the Random Forest achieved **83.82% test accuracy** and **81.16% 5-fold cross-validation accuracy**, outperforming the compared single Decision Tree models on these metrics.

## Interview Questions Covered

The notebook also includes short answers covering:

1. How a Decision Tree works.
2. Entropy and information gain.
3. Why Random Forest can outperform a single Decision Tree.
4. Overfitting and ways to prevent it.
5. Bootstrap aggregating (bagging).
6. Decision Tree visualisation using Scikit-learn.
7. Feature importance.
8. Advantages and disadvantages of Random Forest.

---

**Repository:** `Task-5-Decision-Trees-RandomForest`  
**Task:** Task 5 — Decision Trees and Random Forest  
