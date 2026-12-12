<div align="center">
  <h1>🫀 ClinML Studio</h1>
  <p><strong>Interactive Clinical &amp; Tabular ML Benchmarking, Stratified Cross-Validation &amp; Permutation Explainability Studio</strong></p>
  <p>
    <a href="https://am-mirzanejad.github.io/ClinML-Studio/"><img src="https://img.shields.io/badge/Live_Studio-Open_Dashboard-0EA5E9?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Live Studio" /></a>
    <img src="https://img.shields.io/badge/Release-v1.0.0-6366F1?style=for-the-badge" alt="Release v1.0.0" />
    <img src="https://img.shields.io/badge/Bilingual-EN_LTR_%7C_FA_RTL-10B981?style=for-the-badge" alt="Bilingual" />
    <img src="https://img.shields.io/badge/Python-3.10%2B-0F294A?style=for-the-badge&logo=python&logoColor=38BDF8" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/License-MIT-0F294A?style=for-the-badge" alt="MIT" />
    <img src="https://komarev.com/ghpvc/?username=AM-mirzanejad-ClinML-Studio&label=Repo+Views&color=0F294A&style=for-the-badge" alt="Repo Views" />
    <a href="https://github.com/AM-mirzanejad/ClinML-Studio/graphs/traffic"><img src="https://img.shields.io/badge/Traffic-Insights-10B981?style=for-the-badge&logo=github" alt="Traffic Insights" /></a>
  </p>
  <p>
    <a href="#-english-documentation">🇺🇸 English Documentation</a> •
    <a href="#-مستندات-فارسی">🇮🇷 مستندات فارسی</a>
  </p>
</div>

<p align="center">
  <img src="./assets/clinml-preview.svg" alt="ClinML Studio Interactive Clinical ML Benchmark Dashboard" width="100%" />
</p>

---

## 🇺🇸 English Documentation

### ✨ Key Features

- 🌐 **Interactive Zero-Server Web Studio (`EN LTR` ↔ `FA RTL`):** Run leakage-free **Stratified K-Fold Cross-Validation (`3`, `5`, `10` folds)** directly in your browser on 6 built-in real-world datasets (**Heart Failure**, **Stroke Risk**, **Diabetes Readmission**, **HR Employee Churn**, **Credit Default Risk**, **Student Success**) or **upload any custom `.csv`** (and download sample CSVs).
- 🔮 **Live What-If Single-Case Predictor:** Enter values for any individual patient, customer, employee, or student and instantly see the Champion Model's predicted probability, risk gauge, and plain-language explanation.
- 📥 **Batch Scored CSV Export & Plain-Language Insights:** Export your dataset with `predicted_prob` and `predicted_label` columns added, plus automatic Data Health & class-imbalance insights.
- 🤖 **Multi-Model Benchmarking (`src/clinml/models.py` & `docs/app.js`):**
  - `Logistic Regression (L2)`, `Gaussian Naive Bayes`, `Bagged Decision Stumps`, `Distance-Weighted KNN (k=7)`
  - Python CLI also auto-integrates `scikit-learn` (`RandomForestClassifier`, `GradientBoostingClassifier`) when installed.
- 🧬 **Clinical Metrics & Explainability:**
  - **ROC-AUC**, **PR-AUC**, **F1**, **Accuracy**, **Precision**, **Recall**, **Brier Score**, **Multi-Model ROC Curve Overlay**, and **Permutation Feature Importance**.
  - **Interactive Decision Threshold Slider (`0.10`–`0.90`):** Live **Confusion Matrix (`TP`, `FP`, `TN`, `FN`)**, Sensitivity, and Specificity.
- 📊 **CLI + Multi-Format Reports (`src/clinml/reporters.py`):** Export **JSON**, **Markdown**, and **Standalone HTML** reports.

### 🚀 Quick Start (Python CLI)

```bash
git clone https://github.com/AM-mirzanejad/ClinML-Studio.git
cd ClinML-Studio
pip install -e .

# Benchmark built-in Heart Failure dataset and generate HTML dashboard
clinml benchmark --dataset heart_failure --format html --output clinml-report.html

# Benchmark any custom CSV dataset
clinml benchmark --csv data.csv --target outcome --folds 5 --format markdown
```

### 🧪 Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

<div dir="rtl">

## 🇮🇷 مستندات فارسی

**ClinML Studio** یک استودیوی تعاملی، دوزبانه (**انگلیسی LTR و فارسی RTL**) و بدون نیاز به سرور برای **بنچمارک مدل‌های یادگیری ماشین بالینی و جدولی**، اعتبارسنجی متقاطع طبقه‌بندی‌شده (**Stratified K-Fold CV**) و تفسیرپذیری مدل‌ها است.

🔗 **نسخهٔ زنده وب:** [ورود به داشبورد تعاملی ClinML Studio](https://am-mirzanejad.github.io/ClinML-Studio/)

### ✨ ویژگی‌های کلیدی

- 🌐 **داشبورد تعاملی در مرورگر (`FA RTL` ↔ `EN LTR`):** بدون نیاز به کدنویسی، روی ۶ دیتاست واقعی (**نارسایی قلبی**، **ریسک سکته**، **دیابت**، **ترک شغل منابع انسانی**، **ریسک نکول اعتبار**، **موفقیت تحصیلی دانشجویان**) آزمایش کنید یا **هر فایل `.csv` دلخواه** را آپلود و نمونه CSV دانلود کنید.
- 🔮 **پیش‌بینی زندهٔ موردی (What-If Predictor):** مقادیر یک بیمار، مشتری، کارمند یا دانشجوی جدید را وارد کنید و در لحظه درصد احتمال، نشانگر ریسک و توضیح ساده را ببینید.
- 📥 **خروجی CSV امتیازدهی‌شده + تحلیل ساده سلامت داده:** دریافت فایل CSV جدید همراه با ستون‌های `predicted_prob` و `predicted_label` + هشدارهای خودکار توازن داده.
- 🧪 **اعتبارسنجی متقاطع بدون نشت داده (`3`، `5`، `10` فولد):** پیش‌پردازش استانداردسازی، پر کردن مقادیر گمشده (میانه) و One-Hot Encoding به‌صورت مجزا درون هر فولد انجام می‌شود.
- 🤖 **مقایسه هم‌زمان ۴ مدل یادگیری ماشین:** `Logistic Regression (L2)`، `Gaussian Naive Bayes`، `Bagged Stump Ensemble` و `Distance-Weighted KNN` (و در نسخه CLI پایتون پشتیبانی خودکار از `RandomForest` و `GradientBoosting` در صورت نصب `scikit-learn`).
- 🎚️ **اسلایدر آستانه تصمیم‌گیری بالینی (`0.10` تا `0.90`):** مشاهده لحظه‌ای ماتریس درهم‌ریختگی (`TP`، `FP`، `TN`، `FN`)، حساسیت (`Sensitivity`) و ویژگی (`Specificity`).
- 📈 **نمودارهای تحلیلی و خروجی‌ها:** رسم هم‌زمان منحنی **ROC** چندمدلی، نمودار **Permutation Feature Importance** و خروجی گزارش در قالب **JSON** و **Markdown**.

### 🚀 اجرای سریع از خط فرمان (CLI)

</div>

```bash
git clone https://github.com/AM-mirzanejad/ClinML-Studio.git
cd ClinML-Studio
pip install -e .

clinml benchmark --dataset heart_failure --format html --output clinml-report.html
python3 -m unittest discover -s tests -v
```
