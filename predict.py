
import pandas as pd
import joblib


# Load the trained model
model = joblib.load("model/pet_adoption_model.pkl")


def predict_adoption(
    animal_type,
    age,
    size,
    health,
    vaccinated,
    fee,
    days_in_shelter
):
    # Prepare pet details
    pet_data = pd.DataFrame([
        {
            "AnimalType": animal_type,
            "Age": age,
            "Size": size,
            "Health": health,
            "Vaccinated": vaccinated,
            "Fee": fee,
            "DaysInShelter": days_in_shelter
        }
    ])

    # Make prediction
    prediction = model.predict(pet_data)[0]

    # Get prediction probabilities
    probabilities = model.predict_proba(pet_data)[0]

    # Get class names
    classes = model.named_steps["classifier"].classes_

    probability_dict = {
        class_name: round(probability * 100, 2)
        for class_name, probability in zip(
            classes,
            probabilities
        )
    }

    return prediction, probability_dict


# Test the function
if __name__ == "__main__":

    result, probabilities = predict_adoption(
        animal_type="Dog",
        age=2,
        size="Small",
        health="Healthy",
        vaccinated="Yes",
        fee=50,
        days_in_shelter=12
    )

    print("\n===== PET ADOPTION RESULT =====")

    print("Prediction:", result)

    print("\nProbabilities:")

    for class_name, probability in probabilities.items():
        print(f"{class_name}: {probability}%")
