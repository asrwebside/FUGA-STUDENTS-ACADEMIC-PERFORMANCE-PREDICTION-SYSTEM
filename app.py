
# ==========================================================
# FUGA UNDERGRADUATE RESULT PREDICTION SYSTEM
# STREAMLIT WEB APPLICATION
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
import plotly.express as px

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="FUGA Academic Predictor",
    page_icon="🎓",
    layout="wide"
)

# ==========================================================
# PATHS
# ==========================================================

DATA_PATH = Path("dataset/student_results.csv")

GPA_MODEL_PATH = Path("models/gpa_prediction_model.pkl")

CLASS_MODEL_PATH = Path("models/classification_model.pkl")

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.header {
    background-color: #064e3b;
    padding: 25px;
    border-radius: 12px;
    color: white;
    text-align: center;
}

.header h1 {
    color: white;
}

.header p {
    color: #d1fae5;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return pd.DataFrame()


@st.cache_resource
def load_models():

    if GPA_MODEL_PATH.exists() and CLASS_MODEL_PATH.exists():

        gpa_model = joblib.load(GPA_MODEL_PATH)

        class_model = joblib.load(CLASS_MODEL_PATH)

        return gpa_model, class_model

    return None, None


df = load_data()

gpa_model, class_model = load_models()

# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="header">

<h1>🎓 FUGA Academic Predictor</h1>

<p>
Federal University Gashua
</p>

<p>
Undergraduate Student Result Prediction System
</p>

</div>
""", unsafe_allow_html=True)

st.write("")

# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Home Dashboard",
        "GPA Prediction",
        "Student Analytics",
        "Administrator Dashboard"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "FUGA Undergraduate Result Prediction System"
)

# ==========================================================
# HOME DASHBOARD
# ==========================================================

if page == "Home Dashboard":

    st.title("System Overview")

    if df.empty:

        st.warning("Dataset not found.")

    else:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            f"{len(df):,}"
        )

        col2.metric(
            "Departments",
            df["Department"].nunique()
        )

        col3.metric(
            "Average GPA",
            round(df["Final_GPA"].mean(), 2)
        )

        col4.metric(
            "Academic Levels",
            df["Level"].nunique()
        )

        st.divider()

        st.subheader("Student Distribution by Department")

        department_counts = (
            df["Department"]
            .value_counts()
            .reset_index()
        )

        department_counts.columns = [
            "Department",
            "Students"
        ]

        fig = px.bar(
            department_counts,
            x="Department",
            y="Students",
            color="Students",
            title="Student Distribution by Department"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("GPA Distribution")

        fig2 = px.histogram(
            df,
            x="Final_GPA",
            nbins=25,
            title="Student GPA Distribution"
        )

        st.plotly_chart(fig2, use_container_width=True)

# ==========================================================
# GPA PREDICTION
# ==========================================================

elif page == "GPA Prediction":

    st.title("Student GPA Prediction")

    st.write(
        "Enter academic information to estimate semester GPA."
    )

    with st.form("gpa_form"):

        col1, col2 = st.columns(2)

        with col1:

            department = st.selectbox(
                "Department",
                [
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
            )

            level = st.selectbox(
                "Academic Level",
                [100, 200, 300, 400]
            )

            semester = st.selectbox(
                "Semester",
                [1, 2]
            )

            previous_cgpa = st.number_input(
                "Previous CGPA",
                min_value=0.0,
                max_value=5.0,
                value=3.0,
                step=0.01
            )

            previous_gpa = st.number_input(
                "Previous Semester GPA",
                min_value=0.0,
                max_value=5.0,
                value=3.0,
                step=0.01
            )

            credit_units = st.number_input(
                "Registered Credit Units",
                min_value=1,
                max_value=30,
                value=18
            )

        with col2:

            attendance = st.number_input(
                "Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                value=80.0
            )

            study_hours = st.number_input(
                "Study Hours Per Week",
                min_value=0.0,
                max_value=80.0,
                value=15.0
            )

            assignment_score = st.number_input(
                "Assignment Score",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            test_score = st.number_input(
                "Test Score",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            carryovers = st.number_input(
                "Previous Carryovers",
                min_value=0,
                max_value=20,
                value=0
            )

        submitted = st.form_submit_button(
            "Predict GPA",
            use_container_width=True
        )

    if submitted:

        if gpa_model is None or class_model is None:

            st.error(
                "Trained models not found. Run train_model.py first."
            )

        else:

            input_data = pd.DataFrame([{

                "Department": department,
                "Level": level,
                "Semester": semester,
                "Previous_CGPA": previous_cgpa,
                "Previous_GPA": previous_gpa,
                "Credit_Units": credit_units,
                "Attendance": attendance,
                "Study_Hours": study_hours,
                "Assignment_Score": assignment_score,
                "Test_Score": test_score,
                "Previous_Carryovers": carryovers

            }])

            predicted_gpa = float(
                gpa_model.predict(input_data)[0]
            )

            predicted_gpa = np.clip(
                predicted_gpa, 0, 5
            )

            predicted_class = class_model.predict(
                input_data
            )[0]

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Semester GPA",
                f"{predicted_gpa:.2f} / 5.00"
            )

            col2.metric(
                "Predicted Academic Class",
                predicted_class
            )

            st.info(
                "This is an experimental prediction based on synthetic data, "
                "not an official university result."
            )


# ==========================================================
# STUDENT ANALYTICS
# ==========================================================

elif page == "Student Analytics":

    st.title("Student Academic Analytics")

    if df.empty:

        st.warning("No dataset available.")

    else:

        department = st.selectbox(
            "Filter by Department",
            ["All Departments"] + sorted(
                df["Department"].unique().tolist()
            )
        )

        filtered_df = df.copy()

        if department != "All Departments":

            filtered_df = filtered_df[
                filtered_df["Department"] == department
            ]

        st.metric(
            "Number of Students",
            len(filtered_df)
        )

        st.metric(
            "Average GPA",
            round(filtered_df["Final_GPA"].mean(), 2)
        )

        fig = px.box(
            filtered_df,
            x="Level",
            y="Final_GPA",
            color="Level",
            title="GPA Distribution by Academic Level"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig2 = px.pie(
            filtered_df,
            names="Academic_Class",
            title="Academic Classification Distribution"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

# ==========================================================
# ADMINISTRATOR DASHBOARD
# ==========================================================

elif page == "Administrator Dashboard":

    st.title("Administrator Dashboard")

    if df.empty:

        st.warning("No dataset available.")

    else:

        st.subheader("Academic Records")

        st.dataframe(
            df.head(100),
            use_container_width=True
        )

        st.subheader("Department Performance")

        department_performance = (
            df.groupby("Department")["Final_GPA"]
            .mean()
            .reset_index()
        )

        fig = px.bar(
            department_performance,
            x="Department",
            y="Final_GPA",
            title="Average GPA by Department"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Academic Dataset",
            data=csv,
            file_name="fuga_student_records.csv",
            mime="text/csv"
        )

