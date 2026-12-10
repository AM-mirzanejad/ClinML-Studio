<div align="center">
  <h1>🫀 ClinML Studio</h1>
  <p><strong>Production Clinical &amp; Tabular ML Benchmarking, Stratified Cross-Validation &amp; Permutation Explainability Studio</strong></p>
  <p>
    <a href="https://am-mirzanejad.github.io/ClinML-Studio/"><img src="https://img.shields.io/badge/Live_Benchmark_Report-View_Dashboard-0EA5E9?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Live Report" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-0F294A?style=for-the-badge&logo=python&logoColor=38BDF8" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT" />
  </p>
</div>

---

## ✨ Features

- 🧪 **Stratified K-Fold Cross-Validation**:Leakage-free fold-wise standardization, median/mode imputation, and one-hot encoding (`src/clinml/preprocessing.py`).
- 🤖 **Multi-Model Benchmarking (`src/clinml/models.py`)**:
  - Pure-NumPy implementations: `LogisticRegressionL2`, `GaussianNaiveBayes`, `BaggedDecisionStumps`, `WeightedKNN`
  - Auto-integrates `scikit-learn` (`RandomForestClassifier`, `GradientBoostingClassifier`) when installed
- 🧬 **Explainability & Clinical Metrics (`src/clinml/metrics.py`)**:
  - **ROC-AUC**, **F1**, **Precision**, **Recall**, **Accuracy**, **Confusion Matrix**, and **Permutation Feature Importance**
- 📊 **Multi-Format Reports (`src/clinml/reporters.py`)**: Markdown leaderboard, JSON metrics, and interactive dark-navy HTML dashboard with SVG ROC curve.

---

## 🚀 Quick Start

```bash
git clone https://github.com/AM-mirzanejad/ClinML-Studio.git
cd ClinML-Studio
pip install -e .

# Benchmark built-in Heart Failure dataset and generate HTML dashboard
clinml benchmark --dataset heart_failure --format html --output clinml-report.html

# Benchmark any custom CSV dataset
clinml benchmark --csv data.csv --target outcome --folds 5 --format markdown
```

## 🧪 Running Tests

```bash
python3 -m unittest discover -s tests -v
```
