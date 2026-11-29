
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Step 1: Load the dataset
df = pd.read_csv("dataset/pet_adoption.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# Step 2: Separate input features and target
X = df.drop("Adopted", axis=1)
y = df["Adopted"]


# Step 3: Identify categorical and numerical columns
categorical_features = [
    "AnimalType",
    "Size",
    "Health",
    "Vaccinated"
]

numerical_features = [
    "Age",
    "Fee",
    "DaysInShelter"
]


# Step 4: Convert categorical values into numbers
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)


# Step 5: Create the Machine Learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Step 6: Create the complete ML pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ]
)


# Step 7: Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# Step 8: Train the model
pipeline.fit(X_train, y_train)

print("\nModel training completed!")


# Step 9: Make predictions on test data
y_pred = pipeline.predict(X_test)


# Step 10: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Step 11: Save the trained model
joblib.dump(
    pipeline,
    "model/pet_adoption_model.pkl"
)

print("\nModel saved successfully!")
