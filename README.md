# 🎓 Learning Style Classification — ML Pipeline

> A complete machine learning pipeline to classify student learning styles (Visual, Auditory, Kinesthetic) from a 30-question questionnaire, based on the paper *"Machine Learning Algorithm for Questionnaire-Based Student Learning Style"* by Yuliansyah et al. (2026).

---

## 📋 Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [Models](#models)
- [Installation](#installation)
- [Usage](#usage)
- [Output Files](#output-files)
- [Comparison with Paper](#comparison-with-paper)
- [Dependencies](#dependencies)

---

## Overview

This project implements a full supervised ML classification pipeline to identify a student's dominant learning style from questionnaire responses. The pipeline covers data loading, exploratory data analysis, preprocessing, class balancing, model training, cross-validation, and rich visualizations — all in a single reproducible notebook.

**Key highlights:**
- 4 classifiers benchmarked: Naïve Bayes, Decision Tree, Random Forest, KNN
- 2 validation strategies: 90:10 (10-fold) and 80:20 (5-fold) stratified cross-validation
- SMOTE applied to handle class imbalance before training
- Dual encoding strategy: ordinal encoding for Naïve Bayes, one-hot encoding for tree/distance-based models
- Model bundle exported as `.pkl` for downstream inference

---

## Results

### Model Accuracy Comparison

| Algorithm | 90:10 (10-fold) | 80:20 (5-fold) |
|---|---|---|
| 🥇 Random Forest | **94.89%** | **94.31%** |
| Naive Bayes | 94.71% | 94.60% |
| KNN | 92.70% | 91.72% |
| Decision Tree | 77.64% | 76.72% |

> All models except Decision Tree comfortably exceed the 90% accuracy baseline. Random Forest achieves the best overall accuracy at **94.89%** (90:10 split).

![Accuracy Comparison Chart](accuracy_comparison.png)

---

## Dataset

| Property | Value |
|---|---|
| Source | Google Sheets (public) |
| Students | 1,186 |
| Features | 30 questionnaire items (S1–S30) |
| Classes | Visual · Auditory · Kinesthetic |
| Response format | T / S / N (ordinal) |

The 30 questions span five psychological aspects:

| Aspect | Questions |
|---|---|
| Self-Character | S1–S7 |
| Interests & Talents | S8–S16 |
| Behaviorism | S17–S19 |
| Emotions | S20–S25 |
| Cognition | S26–S30 |

Five engineered meta-features are also included in the dataset: `Visual_Score`, `Auditory_Score`, `Kinesthetic_Score`, `Dominant_Score_Gap`, and `Questions_Answered`.

---

## Project Structure

```
learning-style-ml-pipeline/
│
├── learning_style_ml_pipeline.py   # Main pipeline script (Colab-ready)
├── README.md                       # This file
│
├── outputs/
│   ├── confusion_matrices.png          # Confusion matrices (all models × both splits)
│   ├── accuracy_comparison.png         # Bar chart: accuracy by model & split
│   ├── fold_accuracy_stability.png     # Box plots: per-fold accuracy distribution
│   ├── feature_importance.png          # Top 20 Random Forest feature importances
│   ├── metrics_90_10_(10-fold).png     # Precision/Recall/F1 for 90:10 split
│   ├── metrics_80_20_(5-fold).png      # Precision/Recall/F1 for 80:20 split
│   └── learning_style_model_data.pkl   # Exported model bundle (RF + metadata)
```

---

## Pipeline Walkthrough

The pipeline is organized into 14 numbered steps:

| Step | Description |
|---|---|
| 1 | Install dependencies & configure global settings |
| 2 | Load dataset from Google Sheets (or local upload) |
| 3 | Exploratory Data Analysis — class distribution, missing values, response heatmaps |
| 4 | Preprocessing — deduplication, casing normalization, mode imputation, label + feature encoding |
| 5 | SMOTE — synthetic oversampling to balance classes |
| 6 | Define models & stratified k-fold evaluation function |
| 7 | Run cross-validation for both scenarios (90:10 and 80:20) |
| 8 | Build results tables — Accuracy, Precision, Recall, F1 per class |
| 9 | Plot confusion matrices for all model × split combinations |
| 10 | Plot per-fold accuracy stability (box plots) |
| 11 | Plot accuracy comparison bar charts |
| 12 | Plot Precision · Recall · F1 per class |
| 13 | Random Forest feature importance analysis (top 20 features) |
| 14 | Final summary table & comparison against paper results; export model bundle |

---

## Models

### Naïve Bayes — `CategoricalNB`
Uses **ordinal encoding** (N=0, S=1, T=2) since `CategoricalNB` requires integer categories starting from 0.

### Decision Tree — `DecisionTreeClassifier(criterion='entropy')`
Information Gain splitting. Uses **one-hot encoding** to avoid imposing false ordinal relationships.

### Random Forest — `RandomForestClassifier(n_estimators=100, criterion='gini')`
Ensemble of 100 trees with Gini impurity. Uses **one-hot encoding**. Also used for feature importance analysis.

### KNN — `KNeighborsClassifier(n_neighbors=5, metric='euclidean')`
k=5 nearest neighbours with Euclidean distance. Uses **one-hot encoding**.

---

## Installation

### Google Colab (Recommended)

Open the notebook directly in Colab and run all cells. Dependencies are installed in Step 1:

```python
!pip install imbalanced-learn scikit-learn pandas numpy matplotlib seaborn
```

### Local Environment

```bash
git clone https://github.com/your-username/learning-style-ml-pipeline.git
cd learning-style-ml-pipeline
pip install -r requirements.txt
jupyter notebook learning_style_ml_pipeline.py
```

**`requirements.txt`**
```
imbalanced-learn
scikit-learn
pandas
numpy
matplotlib
seaborn
```

---

## Usage

### Run the Full Pipeline

In Google Colab: **Runtime → Run all**

The pipeline will automatically fetch the dataset from Google Sheets, run all 14 steps, and save plots and the model bundle.

### Switch to a Local Dataset

Comment out Option A and uncomment Option B in Step 2:

```python
# Option B: Local / Colab upload
from google.colab import files
import io
uploaded = files.upload()
df_raw = pd.read_csv(io.BytesIO(list(uploaded.values())[0]))
```

### Load the Exported Model for Inference

```python
import pickle
import pandas as pd

# Load model bundle
with open('learning_style_model_data.pkl', 'rb') as f:
    bundle = pickle.load(f)

model          = bundle['model']            # Trained Random Forest
feature_cols   = bundle['feature_columns']  # OHE column names (order matters)
label_names    = bundle['label_names']      # ['Auditory', 'Kinesthetic', 'Visual']

# Prepare a new student's responses (30 questions, values: T / S / N)
new_response = pd.DataFrame([{
    'S1': 'T', 'S2': 'S', 'S3': 'N', # ... all 30 questions
}])

# One-hot encode to match training features
new_encoded = pd.get_dummies(new_response).reindex(columns=feature_cols, fill_value=0)

# Predict
prediction = model.predict(new_encoded)
print(f"Predicted Learning Style: {label_names[prediction[0]]}")
```

---

## Output Files

| File | Description |
|---|---|
| `confusion_matrices.png` | 2×4 grid of heatmaps — all 4 models across both validation splits |
| `accuracy_comparison.png` | Side-by-side bar charts for 90:10 and 80:20 accuracy |
| `fold_accuracy_stability.png` | Box plots showing accuracy variance across folds per model |
| `feature_importance.png` | Horizontal bar chart — top 20 OHE features by RF importance |
| `metrics_*.png` | Grouped bar charts for Precision, Recall, and F1 per learning style |
| `learning_style_model_data.pkl` | Serialized dict: `{model, feature_columns, label_names}` |

---

## Comparison with Paper

Our implementation surpasses the original paper's reported results across all models:

| Algorithm | Paper 90:10 | Ours 90:10 | Paper 80:20 | Ours 80:20 |
|---|---|---|---|---|
| Naive Bayes | 90.60% | **94.71%** | 90.60% | **94.60%** |
| Decision Tree | 72.48% | **77.64%** | 69.23% | **76.72%** |
| Random Forest | 87.09% | **94.89%** | 89.32% | **94.31%** |
| KNN | 88.37% | **92.70%** | 88.46% | **91.72%** |

The gains are primarily attributed to SMOTE-based class balancing and the dual encoding strategy (ordinal for NB, one-hot for the rest).

---

## Dependencies

| Library | Purpose |
|---|---|
| `scikit-learn` | Models, encoders, cross-validation, metrics |
| `imbalanced-learn` | SMOTE for class balancing |
| `pandas` | Data loading and tabular manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting and chart generation |
| `seaborn` | Heatmaps and styled charts |

---

## Citation

> Yuliansyah et al. (2026). *Machine Learning Algorithm for Questionnaire-Based Student Learning Style.*

---

## License

This project is open-source and available under the [MIT License](LICENSE).
