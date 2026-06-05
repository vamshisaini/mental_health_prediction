
# =========================================================
#        Mental Health Prediction Streamlit App
# =========================================================

# ---------------------------------------------------------
# Import Required Libraries
# ---------------------------------------------------------

import streamlit as st
import pandas as pd
import joblib
import warnings

warnings.filterwarnings("ignore")

# =========================================================
#                  PAGE CONFIGURATION
# =========================================================

st.set_page_config(

    page_title="Mental Health Prediction",

    page_icon="🧠",

    layout="centered"

)

# =========================================================
#              LOAD MODEL + PREPROCESSORS
# =========================================================

# We are loading:
# 1. Trained Machine Learning Model
# 2. OneHotEncoder
# 3. MinMaxScaler

@st.cache_resource
def load_artifacts():

    artifacts = joblib.load(
        "mental_health_prediction.pkl"
    )

    return (

        artifacts["model"],

        artifacts["cat_encoded"],

        artifacts["num_encoded"]

    )

# Load all artifacts

model, cat_encoded, num_encoded = load_artifacts()

# =========================================================
#                  COLUMN DEFINITIONS
# =========================================================

# Numerical Columns

NUM_COLS = [

    "Age",

    "Avg_Daily_Usage_Hours",

    "Sleep_Hours_Per_Night",

    "Mental_Health_Score"

]

# Categorical Columns

CAT_COLS = [

    "Gender",


    "Academic_Level",

    "Most_Used_Platform",

    "Affects_Academic_Performance",


]

# =========================================================
#                        TITLE
# =========================================================

st.title("🧠 Mental Health Prediction App")

st.write(
    """
    This application predicts the mental health impact
    based on social media usage patterns.
    """
)

st.divider()

# =========================================================
#                    USER INPUTS
# =========================================================

st.subheader("Enter User Information")

# ---------------------------------------------------------
# Age
# ---------------------------------------------------------

age = st.number_input(

    "Enter Age",

    min_value=10,

    max_value=100,

    value=20

)

# ---------------------------------------------------------
# Gender
# ---------------------------------------------------------

gender = st.selectbox(

    "Select Gender",

    cat_encoded.categories_[0]

)

# ---------------------------------------------------------
# Platform
# ---------------------------------------------------------


academic_level = st.selectbox(

    "Academic Level",

    cat_encoded.categories_[1]

)

# ---------------------------------------------------------
# Daily Usage
# ---------------------------------------------------------

daily_usage = st.slider(

    "Average Daily Usage Hours",

    min_value=0.0,

    max_value=24.0,

    value=5.0

)

# ---------------------------------------------------------
# Sleep Hours
# ---------------------------------------------------------

sleep_hours = st.slider(

    "Sleep Hours Per Night",

    min_value=0.0,

    max_value=12.0,

    value=7.0

)

# ---------------------------------------------------------
# Mental Health Score
# ---------------------------------------------------------

mental_score = st.slider(

    "Mental Health Score",

    min_value=0.0,

    max_value=10.0,

    value=5.0

)

# ---------------------------------------------------------
# Relationship Status
# ---------------------------------------------------------


platform = st.selectbox(

    "Most Used Platform",

    cat_encoded.categories_[2]

)

# ---------------------------------------------------------
# Occupation
# ---------------------------------------------------------

affects_academic_performance = st.selectbox(

    "Affects Academic Performance",

    cat_encoded.categories_[3]

)

# =========================================================
#                  PREDICTION BUTTON
# =========================================================

if st.button("Predict Mental Health Impact"):

    # =====================================================
    #              NUMERICAL DATAFRAME
    # =====================================================

    num_df = pd.DataFrame(

        [[

            age,

            daily_usage,

            sleep_hours,

            mental_score

        ]],

        columns=NUM_COLS

    )

    # =====================================================
    #                 SCALE NUMERICAL DATA
    # =====================================================

    num_scaled = pd.DataFrame(

        num_encoded.transform(num_df),

        columns=NUM_COLS

    )

    # =====================================================
    #            CATEGORICAL DATAFRAME
    # =====================================================

    cat_df_raw = pd.DataFrame({
    "Gender": gender,
    "Academic_Level": academic_level,
    "Most_Used_Platform": platform,
    "Affects_Academic_Performance": affects_academic_performance
}, index=[0])
    # =====================================================
    #            APPLY ONE HOT ENCODING
    # =====================================================

    cat_transformed = cat_encoded.transform(

        cat_df_raw

    )

    # =====================================================
    #   CONVERT SPARSE MATRIX TO NUMPY ARRAY IF NEEDED
    # =====================================================

    if hasattr(cat_transformed, "toarray"):

        cat_transformed = cat_transformed.toarray()

    # =====================================================
    #      CREATE DATAFRAME OF ENCODED FEATURES
    # =====================================================

    cat_df = pd.DataFrame(

        cat_transformed,

        columns=cat_encoded.get_feature_names_out(

            CAT_COLS

        )

    )

    # =====================================================
    #           COMBINE FINAL INPUT DATA
    # =====================================================

    final_df = pd.concat(

        [

            num_scaled,

            cat_df

        ],

        axis=1

    )

    # =====================================================
    #         MATCH TRAINING FEATURE COLUMNS
    # =====================================================

    # This ensures:
    # - same column order
    # - no missing columns
    # - avoids prediction errors

    expected_cols = model.feature_names_in_

    for col in expected_cols:

        if col not in final_df.columns:

            final_df[col] = 0

    # Arrange columns in correct order

    final_df = final_df[expected_cols]

    # =====================================================
    #                  MODEL PREDICTION
    # =====================================================

    prediction = model.predict(

        final_df

    )[0]

    # =====================================================
    #             PREDICTION PROBABILITY
    # =====================================================

    probability = model.predict_proba(

        final_df

    )[0]

    # =====================================================
    #                    RESULTS
    # =====================================================

    st.divider()

    st.success(

        f"Predicted Mental Health Impact: {prediction}"

    )

    # =====================================================
    #               PREDICTION CONFIDENCE
    # =====================================================

   # =====================================================
#                  MODEL PREDICTION
# =====================================================

    prediction = model.predict(final_df)[0]

# =====================================================
#             CONVERT TO YES / NO
# =====================================================

    if prediction == 1:

        result = "Neutral"

    elif prediction==2:

        result = "Positive"
    else:
        result = 'Negative'

# =====================================================
#             PREDICTION PROBABILITY
# =====================================================

    probability = model.predict_proba(final_df)[0]

# =====================================================
#                    RESULTS
# =====================================================

    st.divider()

    if result == "Positive":

        st.success(
            "✅ Overall Impact on Mental Health: Positive"
        )

    elif result == 'Negative':
        st.success('✅ Overall Impact on Mental Health:Negative')

    else:
        st.error(
            "❌ Overall Impact on Mental Health: Neutral"
        )