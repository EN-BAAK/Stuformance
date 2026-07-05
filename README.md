# 🎓 Student Performance Prediction (MLflow + Modular ML Pipeline)

This project is a complete end-to-end Machine Learning pipeline built with **scikit-learn**, **MLflow**, and a modular architecture.

The goal is to predict a student's **Math Score** based on demographic and academic features.

---

# 🚀 Project Goal

We aim to build a machine learning model that can predict:

> 🎯 **Math Score of a student**

using features such as:
- Parental education level
- Lunch type
- Test preparation course
- Reading and writing scores
- Demographic information

---

# 📊 Dataset

The dataset used in this project is from Kaggle:

👉 https://www.kaggle.com/datasets/spscientist/students-performance-in-exams

### Features:

- `race/ethnicity`
- `parental level of education`
- `lunch`
- `test preparation course`
- `math score` (target)
- `reading score`
- `writing score`

---

# 🏗️ Project Structure

```text
student-performance-mlflow/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluation.py
│   ├── visualization.py
│   ├── mlflow_logger.py
│   └── utils.py
│
├── train.py
├── requirements.txt
└── README.md
```

# ⚙️ Installation
1. Clone the repository
```Bash
git clone [https://github.com/EN-BAAK/Stuformance.git](https://github.com/EN-BAAK/Stuformance.git)
cd student-performance-mlflow
```

2. Create virtual environment
```Bash
python -m venv venv
```
Activate it:

Windows:

```Bash
venv\Scripts\activate
```

Mac/Linux:

```Bash
source venv/bin/activate
```

3. Install dependencies
```Bash
pip install -r requirements.txt
```

# 📂 Data Setup
⚠️ IMPORTANT:
The dataset is NOT included in this repository.
You must download it manually:
👉 https://www.kaggle.com/datasets/spscientist/students-performance-in-exams

Then place it here:

```Plaintext
data/StudentsPerformance.csv
Final structure:
```

```Plaintext
data/
└── StudentsPerformance.csv
```

# 🚀 How to Run the Project
1. Run MLflow UI
```Bash
mlflow ui
```

Then open:
👉 http://127.0.0.1:5000

2. Run Training Pipeline
```Bash
python train.py
```

# 📦 Outputs Folder
Generated automatically during execution:

```Plaintext
outputs/
├── figures/
├── reports/
└── models/
```

⚠️ This folder is ignored in .gitignore

# 🧠 MLflow Tracking
This project uses MLflow for experiment tracking.
Each run includes:

Model parameters

Evaluation metrics

Saved model

Generated plots

Dataset report

# 📌 Key Technologies
Python 🐍

scikit-learn 🤖

MLflow 📊

pandas 📑

matplotlib 📈

# 🔥 Project Highlights
Modular ML architecture (production-style)

Multi-model training

MLflow experiment tracking

Clean separation of concerns

Reproducible pipeline

# 👨‍💻 Author
Built as a learning project for:
Machine Learning pipelines
MLflow tracking
MLOps fundamentals

Completely made by ```EN-BAAK```