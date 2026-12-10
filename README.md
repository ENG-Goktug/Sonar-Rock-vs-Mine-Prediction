# Sonar Rock vs. Mine Classification

A supervised machine learning project that classifies underwater sonar return signals as either a **Rock (`R`)** or a **Metal Cylinder / Mine (`M`)** using Logistic Regression.

## Overview

In underwater navigation and naval defense, distinguishing between harmless seabed rocks and metallic mines from sonar echoes is critical. This project trains a binary classification model on frequency-modulated sonar bounce signals to automate target identification based on signal energy distributions across 60 frequency bands.

## Dataset

The dataset (`sonar_data.csv`) contains **208 observations** and **61 columns** with no header row:
* **Features (`0`–`59`):** 60 numerical attributes representing the energy within a specific frequency band, normalized between `0.0` and `1.0`.
* **Target (`60`):** Categorical class label (`M` for Mine, `R` for Rock).

| Class | Label | Sample Count | Share |
| :--- | :---: | :---: | :---: |
| Mine (Metal Cylinder) | `M` | 111 | 53.4% |
| Rock | `R` | 97 | 46.6% |

## Methodology & Workflow

1. **Exploratory Data Analysis:** Inspected dataset dimensions `(208, 61)`, summary statistics (`describe()`), class balance (`value_counts()`), and class-wise feature means (`groupby(60).mean()`).
2. **Train-Test Split:** Partitioned the dataset into 90% training (`187` samples) and 10% testing (`21` samples) using stratified sampling (`stratify=Y`, `random_state=1`) to preserve the original class distribution.
3. **Model Training:** Fitted a `LogisticRegression` classifier (`lbfgs` solver) on the 60-dimensional feature space.
4. **Inference Pipeline:** Built a standalone prediction block that converts a 60-feature sonar reading tuple into a reshaped NumPy array (`(1, -1)`) and outputs the predicted object class.

## Results

| Metric | Score |
| :--- | :---: |
| Training Accuracy | **83.42%** (`0.8342`) |
| Test Accuracy | **76.19%** (`0.7619`) |

## Project Structure

```text
├── rock_vs_mine.ipynb    # Jupyter Notebook containing EDA, model training, evaluation, and inference
├── sonar_data.csv        # Sonar frequency signal dataset (208 samples, 61 columns)
├── requirements.txt      # Python package dependencies
└── .gitignore            # Excludes local virtual environment and cache files
```
## Tech Stack

-Python 3.12

-NumPy – Array manipulation and input reshaping for single-sample inference

-Pandas – Data loading, inspection, and statistical aggregation

-Scikit-learn – Stratified data splitting, Logistic Regression modeling, and accuracy evaluation
