"""
Week 2 Task: Supervised Machine Learning Models
Reproducible implementation using scikit-learn built-in datasets.

Install:
    pip install scikit-learn numpy

Run:
    python supervised_ml_models.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)

RANDOM_STATE = 42
TEST_SIZE = 0.20

def run_classification():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=data.target
    )
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
    }
    print("\\nCLASSIFICATION: Breast Cancer Wisconsin dataset")
    print("Target: 0 = malignant, 1 = benign")
    for name, model in models.items():
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        print(f"\\n{name}")
        print(f"Accuracy : {accuracy_score(y_test, prediction):.4f}")
        print(f"Precision: {precision_score(y_test, prediction):.4f}")
        print(f"Recall   : {recall_score(y_test, prediction):.4f}")
        print(f"F1-score : {f1_score(y_test, prediction):.4f}")
        print("Confusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(y_test, prediction))

def run_regression():
    data = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    print("\\nREGRESSION: Diabetes dataset")
    print(f"MAE : {mean_absolute_error(y_test, prediction):.4f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, prediction)):.4f}")
    print(f"R2  : {r2_score(y_test, prediction):.4f}")

if __name__ == "__main__":
    run_classification()
    run_regression()
