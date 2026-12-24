
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Visualization settings
sns.set_theme(style="whitegrid")

# Load dataset
file_path = Path("dataset/student_results.csv")

if not file_path.exists():
    raise FileNotFoundError(
        "Dataset not found. Run generate_dataset.py first."
    )

df = pd.read_csv(file_path)

# Create visualization directory
output_dir = Path("eda_results")
output_dir.mkdir(exist_ok=True)

# =====================================================
# 1. DATASET OVERVIEW
# =====================================================

print("\n========== DATASET OVERVIEW ==========")

print("\nFirst five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

# =====================================================
# 2. MISSING VALUES
# =====================================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

# =====================================================
# 3. DUPLICATE RECORDS
# =====================================================

print("\n========== DUPLICATE RECORDS ==========")

print("Duplicate records:", df.duplicated().sum())

# =====================================================
# 4. ACADEMIC CLASS DISTRIBUTION
# =====================================================

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="Academic_Class",
    order=[
        "First Class",
        "Second Class Upper",
        "Second Class Lower",
        "Third Class",
        "Pass",
        "Fail"
    ]
)

plt.title("Distribution of Student Academic Classification")
plt.xlabel("Academic Classification")
plt.ylabel("Number of Students")
plt.xticks(rotation=25)

plt.tight_layout()
plt.savefig(output_dir / "academic_class_distribution.png")
plt.show()

# =====================================================
# 5. GPA DISTRIBUTION
# =====================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Final_GPA"],
    bins=30,
    kde=True
)

plt.title("Distribution of Students' Final GPA")
plt.xlabel("Final GPA")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.savefig(output_dir / "gpa_distribution.png")
plt.show()

# =====================================================
# 6. PERFORMANCE BY DEPARTMENT
# =====================================================

plt.figure(figsize=(13, 7))

department_gpa = (
    df.groupby("Department")["Final_GPA"]
    .mean()
    .sort_values(ascending=False)
)

sns.barplot(
    x=department_gpa.index,
    y=department_gpa.values
)

plt.title("Average Student GPA by Department")
plt.xlabel("Department")
plt.ylabel("Average GPA")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.savefig(output_dir / "department_performance.png")
plt.show()

# =====================================================
# 7. PERFORMANCE BY LEVEL
# =====================================================

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Level",
    y="Final_GPA"
)

plt.title("Academic Performance by Student Level")
plt.xlabel("Academic Level")
plt.ylabel("Final GPA")

plt.tight_layout()
plt.savefig(output_dir / "level_performance.png")
plt.show()

# =====================================================
# 8. ATTENDANCE AND GPA RELATIONSHIP
# =====================================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Attendance",
    y="Final_GPA",
    alpha=0.5
)

plt.title("Relationship Between Attendance and GPA")
plt.xlabel("Attendance (%)")
plt.ylabel("Final GPA")

plt.tight_layout()
plt.savefig(output_dir / "attendance_vs_gpa.png")
plt.show()

# =====================================================
# 9. STUDY HOURS AND GPA RELATIONSHIP
# =====================================================

plt.figure(figsize=(9, 6))

sns.regplot(
    data=df,
    x="Study_Hours",
    y="Final_GPA",
    scatter_kws={"alpha": 0.3}
)

plt.title("Relationship Between Study Hours and GPA")
plt.xlabel("Study Hours per Week")
plt.ylabel("Final GPA")

plt.tight_layout()
plt.savefig(output_dir / "study_hours_vs_gpa.png")
plt.show()

# =====================================================
# 10. CORRELATION ANALYSIS
# =====================================================

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 9))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix of Student Academic Features")

plt.tight_layout()
plt.savefig(output_dir / "correlation_matrix.png")
plt.show()

# =====================================================
# 11. AVERAGE GPA BY DEPARTMENT AND LEVEL
# =====================================================

performance_table = pd.pivot_table(
    df,
    values="Final_GPA",
    index="Department",
    columns="Level",
    aggfunc="mean"
)

print("\n========== DEPARTMENT AND LEVEL ANALYSIS ==========")
print(performance_table.round(2))

# =====================================================
# 12. SAVE ANALYSIS REPORT
# =====================================================

report = df.groupby("Department").agg(
    Student_Count=("Student_ID", "count"),
    Average_GPA=("Final_GPA", "mean"),
    Highest_GPA=("Final_GPA", "max"),
    Lowest_GPA=("Final_GPA", "min")
)

report.to_csv(output_dir / "department_analysis.csv")

print("\n========================================")
print("EDA COMPLETED SUCCESSFULLY")
print("========================================")

print("Visualizations saved in:", output_dir)
