
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# FUGA STUDENT RESULT PREDICTION SYSTEM
# ==========================================

np.random.seed(42)

# Number of student records
N = 5000

# Academic departments
departments = [
    "Computer Science",
    "Mathematics",
    "Biology",
    "Chemistry",
    "Physics",
    "Microbiology",
    "Economics",
    "Accounting",
    "Political Science",
    "Geography"
]

# Generate academic information
df = pd.DataFrame({
    "Student_ID": [
        f"FUGA{str(i).zfill(5)}"
        for i in range(1, N + 1)
    ],

    "Department": np.random.choice(departments, N),

    "Level": np.random.choice(
        [100, 200, 300, 400], N
    ),

    "Semester": np.random.choice([1, 2], N),

    "Previous_CGPA": np.round(
        np.random.uniform(1.0, 5.0, N), 2
    ),

    "Previous_GPA": np.round(
        np.random.uniform(1.0, 5.0, N), 2
    ),

    "Credit_Units": np.random.randint(12, 25, N),

    "Attendance": np.round(
        np.random.uniform(40, 100, N), 1
    ),

    "Study_Hours": np.round(
        np.random.uniform(2, 35, N), 1
    ),

    "Assignment_Score": np.round(
        np.random.uniform(20, 100, N), 1
    ),

    "Test_Score": np.round(
        np.random.uniform(20, 100, N), 1
    ),

    "Previous_Carryovers": np.random.randint(0, 6, N)
})

# ==========================================
# GENERATE SYNTHETIC SEMESTER GPA
# ==========================================

noise = np.random.normal(0, 0.30, N)

gpa = (
    0.30 * df["Previous_CGPA"]
    + 0.25 * df["Previous_GPA"]
    + 0.10 * (df["Attendance"] / 100 * 5)
    + 0.05 * (df["Study_Hours"] / 35 * 5)
    + 0.15 * (df["Assignment_Score"] / 100 * 5)
    + 0.15 * (df["Test_Score"] / 100 * 5)
    - 0.12 * df["Previous_Carryovers"]
    + noise
)

df["Final_GPA"] = np.round(
    np.clip(gpa, 0, 5), 2
)

# ==========================================
# ACADEMIC CLASSIFICATION
# PROVISIONAL 5-POINT SCALE
# ==========================================

def classify_gpa(gpa):

    if gpa >= 4.50:
        return "First Class"

    elif gpa >= 3.50:
        return "Second Class Upper"

    elif gpa >= 2.40:
        return "Second Class Lower"

    elif gpa >= 1.50:
        return "Third Class"

    elif gpa >= 1.00:
        return "Pass"

    else:
        return "Fail"


df["Academic_Class"] = df["Final_GPA"].apply(
    classify_gpa
)

# ==========================================
# SAVE DATASET
# ==========================================

dataset_folder = Path("dataset")
dataset_folder.mkdir(exist_ok=True)

file_path = dataset_folder / "student_results.csv"

df.to_csv(file_path, index=False)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n================================")
print("FUGA DATASET GENERATED SUCCESSFULLY")
print("================================")

print("Total records:", len(df))
print("Total features:", len(df.columns))

print("\nFirst five records:")
print(df.head())

print("\nAcademic classification distribution:")
print(df["Academic_Class"].value_counts())

print("\nDataset saved at:", file_path)

print("\nDataset information:")
df.info()
