import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load Dataset
df = pd.read_csv("/amazon.csv")   # Change path if necessary

print(df.head())
print(df.info())

# Remove Duplicates
df.drop_duplicates(inplace=True)

# Handle Missing Values
df["rating_count"] = df["rating_count"].fillna("0")

# Data Cleaning

# Discounted Price
df["discounted_price"] = (
    df["discounted_price"]
    .str.replace("₹", "", regex=False)
    .str.replace(",", "", regex=False)
)

# Actual Price
df["actual_price"] = (
    df["actual_price"]
    .str.replace("₹", "", regex=False)
    .str.replace(",", "", regex=False)
)

# Discount Percentage
df["discount_percentage"] = (
    df["discount_percentage"]
    .str.replace("%", "", regex=False)
)

# Rating Count
df["rating_count"] = (
    df["rating_count"]
    .astype(str)
    .str.replace(",", "", regex=False)
)

# Convert numeric columns
numeric_cols = [
    "discounted_price",
    "actual_price",
    "discount_percentage",
    "rating",
    "rating_count"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill missing values with median
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

print(df[numeric_cols].isnull().sum())

# Exploratory Data Analysis

# Histogram
df[numeric_cols].hist(figsize=(12,8))
plt.tight_layout()
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="Blues")
plt.show()

# Boxplot
plt.figure(figsize=(10,5))
sns.boxplot(data=df[numeric_cols])
plt.xticks(rotation=45)
plt.show()

# Pairplot
sns.pairplot(df[numeric_cols])
plt.show()

# Feature Selection
X = df[[
    "actual_price",
    "discounted_price",
    "discount_percentage",
    "rating_count",
    "category"
]]

X = pd.get_dummies(X, columns=["category"])

# Target Variable
y = df["rating"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Random Forest Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, prediction)
mse = mean_squared_error(y_test, prediction)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, prediction)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE :", rmse)
print("R2 Score :", r2)

# Actual vs Predicted
plt.figure(figsize=(8,6))
plt.scatter(y_test, prediction)
plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs Predicted Rating")
plt.show()

# Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance.sort_values(ascending=False).head(10).plot(
    kind="bar",
    figsize=(10,5)
)

plt.title("Top 10 Important Features")
plt.show()

# Predict New Data
new_prediction = model.predict(X.iloc[:5])

print("New Predictions:")
print(new_prediction)

# Save Model
joblib.dump(model, "amazon_random_forest_model.pkl")
print("Model Saved Successfully.")
