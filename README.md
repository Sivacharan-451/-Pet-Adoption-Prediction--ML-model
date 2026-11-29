# Pet Adoption Prediction System

## Project Overview

The Pet Adoption Prediction System is a beginner-friendly Machine Learning project that predicts whether a pet is likely to be adopted based on its characteristics.

The project uses Python, Pandas, Scikit-learn and Streamlit.

## Features

- Pet adoption prediction
- Dog and Cat selection
- Age, size and health inputs
- Vaccination status
- Adoption fee and shelter duration
- Machine Learning model prediction
- Interactive Streamlit web interface

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
pet-adoption-prediction/
├── dataset/
│   └── pet_adoption.csv
├── model/
│   └── pet_adoption_model.pkl
├── analyze.py
├── train.py
├── test_model.py
├── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

## Test the Model

```bash
python test_model.py
```

## Run the Application

```bash
python -m streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

## Machine Learning Algorithm

The project uses a Random Forest Classifier.

Categorical features are converted using One-Hot Encoding, and the preprocessing steps are combined with the model using a Scikit-learn Pipeline.

## Dataset

The dataset contains pet-related features such as:

- Animal type
- Age
- Size
- Health condition
- Vaccination status
- Adoption fee
- Days in shelter
- Adoption outcome

## Disclaimer

This project uses a small synthetic dataset created for educational purposes. The model's predictions are not reliable real-world adoption forecasts.

## Author

Created as a beginner Machine Learning project.
