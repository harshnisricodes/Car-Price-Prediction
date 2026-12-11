import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/car data.csv")

# Display dataset shape
print("Dataset Shape:", data.shape)

# Display first 5 rows
print("\nFirst 5 Rows:")
print(data.head())

# Display column names
print("\nColumn Names:")
print(data.columns.tolist())

# Dataset information
print("\nDataset Information:")
data.info()

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Reset index
data = data.reset_index(drop=True)

# Display cleaned dataset shape
print("\nDataset Shape After Cleaning:")
print(data.shape)

# Verify duplicate records
print("\nDuplicates After Cleaning:")
print(data.duplicated().sum())

# Verify missing values
print("\nMissing Values After Cleaning:")
print(data.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

print("\nDataset Loaded Successfully!")

# ==============================
# EXPLORATORY DATA ANALYSIS
# ==============================

import os

os.makedirs("screenshots", exist_ok=True)

# 1. Selling Price Distribution
plt.figure(figsize=(10, 5))
sns.histplot(data["Selling_Price"], bins=20, kde=True)
plt.title("Distribution of Car Selling Prices")
plt.xlabel("Selling Price (Lakhs)")
plt.ylabel("Number of Cars")
plt.savefig("screenshots/price_distribution.png",
            dpi=300, bbox_inches="tight")
plt.show()

print("Price Distribution Graph Saved!")

# 2. Mileage vs Selling Price

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=data,
    x="Driven_kms",
    y="Selling_Price",
    hue="Fuel_Type",
    s=80
)

plt.title("Mileage vs Car Selling Price")
plt.xlabel("Kilometers Driven")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()

plt.savefig(
    "screenshots/mileage_vs_price.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Mileage vs Price Graph Saved!")

# 3. Brand-wise Average Selling Price

# Extract brand name from car name
data["Brand"] = data["Car_Name"].apply(
    lambda x: x.split()[0].capitalize()
)

# Calculate average selling price by brand
brand_prices = data.groupby("Brand")["Selling_Price"].mean()
brand_prices = brand_prices.sort_values(ascending=False)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=brand_prices.values,
    y=brand_prices.index
)

plt.title("Average Selling Price by Car Brand")
plt.xlabel("Average Selling Price (Lakhs)")
plt.ylabel("Car Brand")
plt.tight_layout()

plt.savefig(
    "screenshots/brand_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Brand Analysis Graph Saved!")

# 4. Manufacturing Year vs Selling Price

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=data,
    x="Year",
    y="Selling_Price",
    hue="Fuel_Type",
    s=80
)

plt.title("Manufacturing Year vs Car Selling Price")
plt.xlabel("Manufacturing Year")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()

plt.savefig(
    "screenshots/year_vs_price.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Year vs Price Graph Saved!")

# ==============================
# FEATURE ENGINEERING
# ==============================

# Calculate car age
current_year = pd.Timestamp.today().year

data["Car_Age"] = current_year - data["Year"]

# Display updated dataset
print("\nDataset After Feature Engineering:")
print(data[["Car_Name", "Year", "Car_Age", "Selling_Price"]].head())

# Display car age statistics
print("\nCar Age Statistics:")
print(data["Car_Age"].describe())

print("\nFeature Engineering Completed!")

# ==============================
# PREPARE FEATURES AND TARGET
# ==============================

# Select input features
X = data.drop(columns=["Selling_Price", "Car_Name", "Year"])

# Select target variable
y = data["Selling_Price"]

# Display feature columns
print("\nFeature Columns:")
print(X.columns.tolist())

# Display dataset shapes
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFeature and Target Preparation Completed!")

# ==============================
# TRAIN TEST SPLIT
# ==============================

from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Display dataset sizes
print("\nTraining and Testing Data:")

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)

print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)

print("\nTrain Test Split Completed!")

# ==============================
# MACHINE LEARNING MODEL IMPORTS
# ==============================

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("\nMachine Learning Libraries Imported Successfully!")

# ==============================
# DATA PREPROCESSING
# ==============================

# Numerical columns
numerical_features = [
    "Present_Price",
    "Driven_kms",
    "Owner",
    "Car_Age"
]

# Categorical columns
categorical_features = [
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Brand"
]

# Numerical preprocessing
numerical_transformer = SimpleImputer(strategy="median")

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

print("\nData Preprocessing Pipeline Created Successfully!")

# ==============================
# MODEL TRAINING
# ==============================

# Create models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

# Train each model
trained_models = {}

for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    print(name, "Model Trained Successfully!")

print("\nAll Models Trained Successfully!")

# ==============================
# MODEL EVALUATION
# ==============================

results = []

for name, model in trained_models.items():

    # Predict car prices
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predictions)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

# Display results
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON:")
print(results_df.round(3).to_string(index=False))

print("\nModel Evaluation Completed!")

# ==============================
# SELECT BEST MODEL
# ==============================

best_model_name = results_df.loc[
    results_df["RMSE"].idxmin(), "Model"
]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

print("Best RMSE:",
      results_df["RMSE"].min())

print("Best R2 Score:",
      results_df.loc[
          results_df["RMSE"].idxmin(), "R2 Score"
      ])

print("\nBest Model Selected Successfully!")

# ==============================
# ACTUAL VS PREDICTED PRICE
# ==============================

# Predict using the best model
best_predictions = best_model.predict(X_test)

# Create comparison graph
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    color="purple",
    alpha=0.7
)

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--"
)

plt.title("Actual vs Predicted Car Prices")
plt.xlabel("Actual Selling Price (Lakhs)")
plt.ylabel("Predicted Selling Price (Lakhs)")

plt.tight_layout()

plt.savefig(
    "screenshots/actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nActual vs Predicted Graph Saved!")

# ==============================
# SAVE TRAINED MODEL
# ==============================

import joblib
import os

# Create models folder
os.makedirs("models", exist_ok=True)

# Save the best model
joblib.dump(
    best_model,
    "models/car_price_model.pkl"
)

print("\nBest Model:", best_model_name)
print("Model Saved Successfully!")
print("Saved Location: models/car_price_model.pkl")

# ==============================
# LOAD AND TEST SAVED MODEL
# ==============================

# Load saved model
loaded_model = joblib.load("models/car_price_model.pkl")

# Predict test data
test_predictions = loaded_model.predict(X_test)

# Display actual and predicted prices
comparison = pd.DataFrame({
    "Actual Price": y_test.values[:10],
    "Predicted Price": test_predictions[:10]
})

print("\nSAMPLE PRICE PREDICTIONS:")
print(comparison.round(2).to_string(index=False))

print("\nSaved Model Loaded and Tested Successfully!")

# ==============================
# USER INPUT CAR PRICE PREDICTION
# ==============================

print("\n===== CAR PRICE PREDICTION SYSTEM =====")

present_price = float(input("Enter Present Price (Lakhs): "))
driven_kms = float(input("Enter Kilometers Driven: "))
fuel_type = input("Enter Fuel Type (Petrol/Diesel/CNG): ").strip().capitalize()
selling_type = input("Enter Selling Type (Dealer/Individual): ").strip().capitalize()
transmission = input("Enter Transmission (Manual/Automatic): ").strip().capitalize()
owner = int(input("Enter Number of Previous Owners: "))
brand = input("Enter Car Brand: ").strip().capitalize()
car_age = int(input("Enter Car Age: "))

# Create input data
new_car = pd.DataFrame([{
    "Present_Price": present_price,
    "Driven_kms": driven_kms,
    "Fuel_Type": fuel_type,
    "Selling_type": selling_type,
    "Transmission": transmission,
    "Owner": owner,
    "Brand": brand,
    "Car_Age": car_age
}])

# Predict price
predicted_price = loaded_model.predict(new_car)[0]

# Prevent negative price predictions
predicted_price = max(0, predicted_price)

print("\n===== PREDICTION RESULT =====")
print("Estimated Selling Price: ₹", round(predicted_price, 2), "Lakhs")

print("\nCar Price Prediction Completed!")