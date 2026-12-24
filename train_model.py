
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier
)

from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression
)

from sklearn.tree import (
    DecisionTreeRegressor,
    DecisionTreeClassifier
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================================================
# 1. LOAD DATASET
# =========================================================

DATA_PATH = Path("dataset/student_results.csv")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Run generate_dataset.py first."
    )

df = pd.read_csv(DATA_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("Dataset shape:", df.shape)

# =========================================================
# 2. DEFINE INPUT FEATURES
# =========================================================

features = [
    "Department",
    "Level",
    "Semester",
    "Previous_CGPA",
    "Previous_GPA",
    "Credit_Units",
    "Attendance",
    "Study_Hours",
    "Assignment_Score",
    "Test_Score",
    "Previous_Carryovers"
]

X = df[features]

# GPA target
y_gpa = df["Final_GPA"]

# Academic classification target
y_class = df["Academic_Class"]

# =========================================================
# 3. PREPROCESSING
# =========================================================

categorical_features = ["Department"]

numerical_features = [
    col for col in features
    if col not in categorical_features
]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numerical_features),
    ("categorical", categorical_transformer, categorical_features)
])

# =========================================================
# 4. SPLIT DATA FOR GPA REGRESSION
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_gpa,
    test_size=0.20,
    random_state=42
)

print("\nGPA DATA SPLIT COMPLETED")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# =========================================================
# 5. REGRESSION MODELS
# =========================================================

regression_models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

regression_results = []

best_regression_model = None
best_regression_rmse = float("inf")
best_regression_name = None

print("\n========== GPA REGRESSION ==========")

for name, algorithm in regression_models.items():

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    regression_results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    if rmse < best_regression_rmse:

        best_regression_rmse = rmse
        best_regression_model = model
        best_regression_name = name

# =========================================================
# 6. SAVE BEST GPA MODEL
# =========================================================

joblib.dump(
    best_regression_model,
    MODEL_DIR / "gpa_prediction_model.pkl"
)

print("\nBEST GPA MODEL:", best_regression_name)

# =========================================================
# 7. CLASSIFICATION MODEL
# =========================================================

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X,
    y_class,
    test_size=0.20,
    random_state=42,
    stratify=y_class
)

classification_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )
}

classification_results = []

best_classification_model = None
best_accuracy = -1
best_classification_name = None

print("\n========== ACADEMIC CLASSIFICATION ==========")

for name, algorithm in classification_models.items():

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    model.fit(X_train_c, y_train_c)

    predictions = model.predict(X_test_c)

    accuracy = accuracy_score(y_test_c, predictions)

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test_c,
            predictions,
            zero_division=0
        )
    )

    classification_results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_classification_model = model
        best_classification_name = name

# =========================================================
# 8. SAVE BEST CLASSIFICATION MODEL
# =========================================================

joblib.dump(
    best_classification_model,
    MODEL_DIR / "classification_model.pkl"
)

print("\nBEST CLASSIFICATION MODEL:",
      best_classification_name)

# =========================================================
# 9. SAVE MODEL COMPARISON RESULTS
# =========================================================

regression_df = pd.DataFrame(regression_results)

classification_df = pd.DataFrame(
    classification_results
)

regression_df.to_csv(
    MODEL_DIR / "regression_comparison.csv",
    index=False
)

classification_df.to_csv(
    MODEL_DIR / "classification_comparison.csv",
    index=False
)

print("\nREGRESSION MODEL COMPARISON")
print(regression_df.to_string(index=False))

print("\nCLASSIFICATION MODEL COMPARISON")
print(classification_df.to_string(index=False))

# =========================================================
# 10. FINAL OUTPUT
# =========================================================

print("\n============================================")
print("FUGA MACHINE LEARNING TRAINING COMPLETED")
print("============================================")

print("Best GPA Model:", best_regression_name)
print("Best GPA RMSE:", round(best_regression_rmse, 4))

print("Best Classification Model:",
      best_classification_name)

print("Best Classification Accuracy:",
      round(best_accuracy, 4))

print("\nModels saved successfully in:", MODEL_DIR)
