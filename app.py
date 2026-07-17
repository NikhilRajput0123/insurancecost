import streamlit as st
import pandas as pd
import joblib

# Load trained model and column names
model = joblib.load("insurance_model.pkl")
columns = joblib.load("columns.pkl")

# Page configuration
st.set_page_config(page_title="Medical Insurance Cost Prediction", page_icon="🏥")

st.title("🏥 Medical Insurance Cost Prediction")
st.write("Enter the details below to predict the estimated medical insurance cost.")

# -----------------------
# User Inputs
# -----------------------

age = st.number_input("Age", min_value=18, max_value=100, value=25)

sex = st.selectbox(
    "Gender",
    ["female", "male"]
)

bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=0
)

smoker = st.selectbox(
    "Smoker",
    ["no", "yes"]
)

region = st.selectbox(
    "Region",
    [
        "northeast",
        "northwest",
        "southeast",
        "southwest"
    ]
)

if st.button("Predict Insurance Cost"):

    # Create dataframe with all columns initialized to 0
    input_df = pd.DataFrame(0, index=[0], columns=columns)

    # Fill numerical features
    input_df["age"] = age
    input_df["bmi"] = bmi
    input_df["children"] = children

    # Fill categorical encoded columns
    if sex == "male":
        input_df["sex_male"] = 1

    if smoker == "yes":
        input_df["smoker_yes"] = 1

    if region == "northwest":
        input_df["region_northwest"] = 1

    elif region == "southeast":
        input_df["region_southeast"] = 1

    elif region == "southwest":
        input_df["region_southwest"] = 1

    # Prediction
    prediction = model.predict(input_df)

    st.success(f"Estimated Medical Insurance Cost: ${prediction[0]:,.2f}")