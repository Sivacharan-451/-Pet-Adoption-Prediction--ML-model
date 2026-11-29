
from predict import predict_adoption


prediction, probabilities = predict_adoption(
    animal_type="Cat",
    age=3,
    size="Small",
    health="Healthy",
    vaccinated="Yes",
    fee=20,
    days_in_shelter=16
)

print("Predicted adoption:", prediction)

print("\nPrediction probabilities:")

for class_name, probability in probabilities.items():
    print(f"{class_name}: {probability}%")
