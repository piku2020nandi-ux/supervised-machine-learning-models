# Supervised Machine Learning Models

## Overview
This project is part of the **AI Pioneers Internship – Week 2 Task**. It focuses on implementing supervised machine learning algorithms using Python and Scikit-learn.

The project demonstrates both classification and regression techniques, including model training, prediction, and performance evaluation.

## Algorithms Implemented

### Classification
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

### Regression
- Linear Regression

## Datasets Used
1. **Breast Cancer Wisconsin Dataset** – Used for classification.
2. **Diabetes Dataset** – Used for regression.

Both datasets are loaded directly from Scikit-learn.

## Technologies Used
- Python
- Scikit-learn
- NumPy

## Evaluation Metrics

**Classification:**
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

**Regression:**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Installation

Install the required libraries:

```bash
pip install scikit-learn numpy
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/your-username/supervised-machine-learning-models.git
```

Navigate to the project directory:

```bash
cd supervised-machine-learning-models
```

Run the Python script:

```bash
python supervised_ml_models.py
```

## Results

The classification models achieved the following accuracy:

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 98.25% |
| KNN | 95.61% |
| Random Forest | 94.74% |
| Decision Tree | 91.23% |

The Linear Regression model achieved an R² score of approximately 0.453.

*Results are based on the selected train-test split and model settings.*

## Project Files
- `supervised_ml_models.py` – Python implementation of all models.
- `Week_2_Supervised_Machine_Learning_Report.docx` – Detailed internship report.

## Author
**Bikram Nandi**

AI Pioneers Internship – Week 2

## Conclusion
This project provides practical experience in supervised machine learning, including data preparation, model training, prediction, and performance evaluation using Scikit-learn.
