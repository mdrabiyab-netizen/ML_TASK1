# ============================================================
# PRODIGY INFOTECH - ML INTERNSHIP
# Task-01: House Price Prediction using Linear Regression
# ============================================================
# What this code does:
#   1. Loads the Kaggle House Prices dataset
#   2. Cleans and prepares the data
#   3. Trains a Linear Regression model
#   4. Evaluates the model with metrics
#   5. Visualizes the results
# ============================================================

# --- STEP 0: Install required libraries (run once in terminal) ---
# pip install pandas numpy scikit-learn matplotlib seaborn

# --- STEP 1: Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  PRODIGY INFOTECH - Task 01: House Price Prediction")
print("=" * 60)

# ============================================================
# STEP 2: LOAD THE DATASET
# ============================================================
# Download train.csv from Kaggle:
# https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data
# Place train.csv in the same folder as this script.

try:
    df = pd.read_csv('train.csv')
    print(f"\n✅ Dataset loaded successfully!")
    print(f"   Rows: {df.shape[0]}, Columns: {df.shape[1]}")
except FileNotFoundError:
    print("\n⚠️  'train.csv' not found!")
    print("   Please download it from Kaggle and place it in the same folder.")
    print("   Link: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data")
    exit()

# ============================================================
# STEP 3: UNDERSTAND THE DATA
# ============================================================
print("\n--- First 5 rows of the dataset ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Basic Statistics ---")
print(df[['SalePrice', 'GrLivArea', 'BedroomAbvGr', 'FullBath']].describe())

# ============================================================
# STEP 4: SELECT FEATURES
# ============================================================
# Features we use (as per task requirement):
#   - GrLivArea     → Square Footage (Above ground living area)
#   - BedroomAbvGr  → Number of Bedrooms
#   - FullBath      → Number of Bathrooms
# Target:
#   - SalePrice     → House Price (what we want to predict)

features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target   = 'SalePrice'

# ============================================================
# STEP 5: HANDLE MISSING VALUES
# ============================================================
print("\n--- Missing Values in Selected Columns ---")
print(df[features + [target]].isnull().sum())

# Fill missing values with the median of each column
df[features] = df[features].fillna(df[features].median())
df[target]   = df[target].fillna(df[target].median())

print("✅ Missing values handled.")

# ============================================================
# STEP 6: REMOVE OUTLIERS (optional but improves model)
# ============================================================
# Remove houses with extremely large area but very low price (data errors)
df = df[~((df['GrLivArea'] > 4000) & (df['SalePrice'] < 200000))]
print(f"✅ Outliers removed. Remaining rows: {len(df)}")

# ============================================================
# STEP 7: PREPARE X (features) and y (target)
# ============================================================
X = df[features]   # Input features
y = df[target]     # Target variable (house price)

print(f"\n✅ Features (X) shape: {X.shape}")
print(f"   Target  (y) shape: {y.shape}")

# ============================================================
# STEP 8: SPLIT DATA INTO TRAINING AND TESTING SETS
# ============================================================
# 80% data for training the model
# 20% data for testing the model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✅ Train size: {X_train.shape[0]} samples")
print(f"   Test  size: {X_test.shape[0]} samples")

# ============================================================
# STEP 9: FEATURE SCALING (Standardization)
# ============================================================
# Scaling ensures all features are on the same scale.
# This helps the model learn better.
scaler  = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("✅ Feature scaling done.")

# ============================================================
# STEP 10: TRAIN THE LINEAR REGRESSION MODEL
# ============================================================
model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\n✅ Model trained successfully!")

# Show what the model learned
print("\n--- Model Coefficients ---")
for feature, coef in zip(features, model.coef_):
    print(f"   {feature:20s}: {coef:,.2f}")
print(f"   {'Intercept':20s}: {model.intercept_:,.2f}")

# ============================================================
# STEP 11: MAKE PREDICTIONS
# ============================================================
y_pred = model.predict(X_test_scaled)

# ============================================================
# STEP 12: EVALUATE THE MODEL
# ============================================================
mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print("  MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"  MAE  (Mean Absolute Error)  : ${mae:>12,.2f}")
print(f"  RMSE (Root Mean Sq. Error)  : ${rmse:>12,.2f}")
print(f"  R²   (Accuracy Score)       : {r2:>13.4f}  ({r2*100:.2f}%)")
print("=" * 50)
print("""
  How to read these:
  - MAE  → On average, our prediction is off by this amount ($)
  - RMSE → Similar to MAE but penalizes large errors more
  - R²   → Closer to 1.0 means better accuracy (e.g. 0.75 = 75% accuracy)
""")

# ============================================================
# STEP 13: VISUALIZATIONS
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Task-01: House Price Prediction - Linear Regression\nProdigy Infotech ML Internship',
             fontsize=14, fontweight='bold', y=1.01)

# --- Plot 1: Actual vs Predicted Prices ---
ax1 = axes[0, 0]
ax1.scatter(y_test, y_pred, alpha=0.5, color='steelblue', edgecolors='white', linewidth=0.5)
ax1.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
ax1.set_xlabel('Actual Price ($)', fontsize=11)
ax1.set_ylabel('Predicted Price ($)', fontsize=11)
ax1.set_title('Actual vs Predicted Prices', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Plot 2: Residuals (Prediction Errors) ---
ax2 = axes[0, 1]
residuals = y_test - y_pred
ax2.scatter(y_pred, residuals, alpha=0.5, color='coral', edgecolors='white', linewidth=0.5)
ax2.axhline(y=0, color='black', linestyle='--', lw=2)
ax2.set_xlabel('Predicted Price ($)', fontsize=11)
ax2.set_ylabel('Residuals (Error) ($)', fontsize=11)
ax2.set_title('Residual Plot\n(Should be random around 0)', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

# --- Plot 3: Feature vs Sale Price ---
ax3 = axes[1, 0]
ax3.scatter(df['GrLivArea'], df['SalePrice'], alpha=0.3, color='mediumseagreen', s=10)
ax3.set_xlabel('Square Footage (GrLivArea)', fontsize=11)
ax3.set_ylabel('Sale Price ($)', fontsize=11)
ax3.set_title('Square Footage vs Sale Price', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)

# --- Plot 4: Feature Importance (Coefficients) ---
ax4 = axes[1, 1]
coef_df = pd.DataFrame({'Feature': features, 'Coefficient': model.coef_})
coef_df = coef_df.sort_values('Coefficient', ascending=True)
colors = ['coral' if c < 0 else 'steelblue' for c in coef_df['Coefficient']]
bars = ax4.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='white')
ax4.set_xlabel('Coefficient Value', fontsize=11)
ax4.set_title('Feature Importance\n(How much each feature affects price)', fontsize=12, fontweight='bold')
ax4.axvline(x=0, color='black', linestyle='-', lw=0.8)
ax4.grid(True, alpha=0.3, axis='x')
for bar, val in zip(bars, coef_df['Coefficient']):
    ax4.text(val + (500 if val >= 0 else -500), bar.get_y() + bar.get_height()/2,
             f'{val:,.0f}', va='center', ha='left' if val >= 0 else 'right', fontsize=10)

plt.tight_layout()
plt.savefig('task01_results.png', dpi=150, bbox_inches='tight')
print("✅ Visualization saved as 'task01_results.png'")
plt.show()

# ============================================================
# STEP 14: PREDICT ON NEW CUSTOM DATA
# ============================================================
print("\n--- Predict Price for a New House ---")

# Example: A house with 2000 sqft, 3 bedrooms, 2 bathrooms
new_house = pd.DataFrame({
    'GrLivArea'    : [1500],
    'BedroomAbvGr' : [4],
    'FullBath'     : [3]
})

new_house_scaled = scaler.transform(new_house)
predicted_price  = model.predict(new_house_scaled)[0]

print(f"\n  House Details:")
print(f"    Square Footage : 1500 sq ft")
print(f"    Bedrooms       : 4")
print(f"    Bathrooms      : 3")
print(f"\n  ➤ Predicted Sale Price: ${predicted_price:,.2f}")

print("\n✅ Task-01 Complete! Well done on your first ML model! 🎉")
print("=" * 60)
