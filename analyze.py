
import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load the dataset
df = pd.read_csv("dataset/pet_adoption.csv")

# Step 2: Display basic information
print("\n===== DATASET INFORMATION =====")
print("Dataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nDataset information:")
df.info()

# Step 3: Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Step 4: Adoption distribution
print("\n===== ADOPTION DISTRIBUTION =====")
print(df["Adopted"].value_counts())

# Step 5: Adoption by animal type
print("\n===== ADOPTION BY ANIMAL TYPE =====")
print(pd.crosstab(df["AnimalType"], df["Adopted"]))

# Step 6: Adoption by vaccination status
print("\n===== ADOPTION BY VACCINATION =====")
print(pd.crosstab(df["Vaccinated"], df["Adopted"]))

# Step 7: Adoption rate by animal type
adoption_rate = (
    df.groupby("AnimalType")["Adopted"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print("\n===== ADOPTION RATE (%) =====")
print(adoption_rate)

# Step 8: Visualize adoption distribution
df["Adopted"].value_counts().plot(
    kind="bar",
    title="Pet Adoption Distribution",
    xlabel="Adoption Status",
    ylabel="Number of Animals"
)

plt.tight_layout()
plt.show()

# Step 9: Visualize adoption by animal type
pd.crosstab(
    df["AnimalType"],
    df["Adopted"]
).plot(
    kind="bar",
    title="Adoption by Animal Type",
    xlabel="Animal Type",
    ylabel="Number of Animals"
)

plt.tight_layout()
plt.show()

# Step 10: Visualize age and adoption
df[df["Adopted"] == "Yes"]["Age"].plot(
    kind="hist",
    bins=8,
    title="Age Distribution of Adopted Pets",
    xlabel="Age in Years",
    ylabel="Number of Adopted Pets"
)

plt.tight_layout()
plt.show()

# Step 11: Visualize vaccination and adoption
pd.crosstab(
    df["Vaccinated"],
    df["Adopted"]
).plot(
    kind="bar",
    title="Vaccination Status and Adoption",
    xlabel="Vaccinated",
    ylabel="Number of Animals"
)

plt.tight_layout()
plt.show()
