
import streamlit as st

from predict import predict_adoption


# Page configuration
st.set_page_config(
    page_title="Pet Adoption Prediction",
    page_icon="🐾",
    layout="centered"
)


# Application title
st.title("🐾 Pet Adoption Prediction System")

st.write(
    "Enter the details of a pet to predict its adoption outcome."
)

st.info(
    "This is an educational ML project using a small synthetic dataset. "
    "Predictions are not reliable real-world adoption forecasts."
)


# Pet details form
st.header("Enter Pet Details")

with st.form("pet_details_form"):

    animal_type = st.selectbox(
        "Animal Type",
        ["Dog", "Cat"]
    )

    age = st.slider(
        "Age (years)",
        min_value=0,
        max_value=20,
        value=2
    )

    size = st.selectbox(
        "Size",
        ["Small", "Medium", "Large"]
    )

    health = st.selectbox(
        "Health Condition",
        ["Healthy", "Good", "Fair"]
    )

    vaccinated = st.selectbox(
        "Vaccinated",
        ["Yes", "No"]
    )

    fee = st.number_input(
        "Adoption Fee",
        min_value=0,
        max_value=100000,
        value=50,
        step=10
    )

    days_in_shelter = st.number_input(
        "Days in Shelter",
        min_value=0,
        max_value=3650,
        value=12,
        step=1
    )

    submitted = st.form_submit_button(
        "Predict Adoption",
        use_container_width=True
    )


# Make prediction after form submission
if submitted:

    prediction, probabilities = predict_adoption(
        animal_type=animal_type,
        age=age,
        size=size,
        health=health,
        vaccinated=vaccinated,
        fee=fee,
        days_in_shelter=days_in_shelter
    )

    st.divider()

    st.header("Prediction Result")

    if prediction == "Yes":
        st.success("Prediction: Likely to be adopted 🐶")
    else:
        st.warning("Prediction: Likely not to be adopted 🐱")

    st.subheader("Model Prediction Scores")

    for class_name, probability in probabilities.items():

        st.write(
            f"{class_name}: {probability}%"
        )

        st.progress(
            int(probability)
        )

    st.caption(
        "These scores represent the model's output, "
        "not guaranteed real-world adoption probabilities."
    )


# Footer
st.divider()

st.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit."
)
