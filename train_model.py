# ============================================
# FILE NAME: train_model.py
# ============================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# LOAD DATASET
# ============================================

df = pd.read_csv("dataset/solar_data.csv")

# ============================================
# DATASET INFORMATION
# ============================================

print("\n========== DATASET HEAD ==========\n")
print(df.head())

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# ============================================
# HANDLE MISSING VALUES
# ============================================

df = df.fillna(df.mean(numeric_only=True))

# ============================================
# REMOVE DUPLICATES
# ============================================

df = df.drop_duplicates()

# ============================================
# CORRELATION HEATMAP
# ============================================

plt.figure(figsize=(18, 12))

sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    annot=False
)

plt.title("Correlation Heatmap")

plt.savefig("images/correlation_heatmap.png")

plt.close()

# ============================================
# FEATURES & TARGET
# ============================================

X = df.drop("generated_power_kw", axis=1)

y = df["generated_power_kw"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# MODEL CREATION
# ============================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# ============================================
# TRAIN MODEL
# ============================================

model.fit(X_train, y_train)

print("\nModel Training Completed")

# ============================================
# PREDICTIONS
# ============================================

y_pred = model.predict(X_test)

# ============================================
# EVALUATION
# ============================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========\n")

print(f"MAE  : {mae}")

print(f"MSE  : {mse}")

print(f"RMSE : {rmse}")

print(f"R2 Score : {r2}")

# ============================================
# ACTUAL VS PREDICTED GRAPH
# ============================================

plt.figure(figsize=(10, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Power")

plt.ylabel("Predicted Power")

plt.title("Actual vs Predicted Solar Power")

plt.savefig("images/actual_vs_predicted.png")

plt.close()

# ============================================
# LINE GRAPH
# ============================================

plt.figure(figsize=(12,6))

plt.plot(
    y_test.values[:50],
    label="Actual"
)

plt.plot(
    y_pred[:50],
    label="Predicted"
)

plt.legend()

plt.title("Actual vs Predicted Line Graph")

plt.savefig("images/line_prediction.png")

plt.close()

# ============================================
# FEATURE IMPORTANCE
# ============================================

importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(12,6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance_df
)

plt.title("Feature Importance")

plt.savefig("images/feature_importance.png")

plt.close()

# ============================================
# SAVE MODEL
# ============================================

joblib.dump(model, "models/solar_model.pkl")

print("\nModel Saved Successfully")