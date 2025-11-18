import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset into a pandas dataframe
df = pd.read_csv('AmesHousing.csv', delimiter=',')
print(f"Dataframe head:")
print(df.head())
#print(df.info())
print(f"Preprocessing data...")
# Drop columns with no potential predictive value
df = df.drop(columns=['Order', 'PID'])

# Drop observations for unusually large houses (outliers)
df = df[df['Gr Liv Area'] <= 4000].copy()

# Preprocessing: overwrite "NA" with "None" to ensure pandas handles the data as documented for these columns
# These none_cols are ones which the metadata confirms that NA is logically the same as None
none_cols = [
    'Alley', 'Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure', 'BsmtFin Type 1', 
    'BsmtFin Type 2', 'FireplaceQu', 'Garage Type', 'Garage Finish', 
    'Garage Qual', 'Garage Cond', 'Pool QC', 'Fence', 'Misc Feature'
]

for col in none_cols:
    if col in df.columns:
        df[col] = df[col].fillna('None')

# Preprocessing: imputation
numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(include='object').columns.tolist()

# Impute numerical columns with the median
for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

# These columns are ones which the metadata is ambiguous on the meaning of NA, so we overwrite NA as Missing to allow pandas to create one-hots on these categories
# This should capture all the categorical columns which were not explicitly selected for none_cols
for col in categorical_cols:
    df[col] = df[col].fillna('Missing')


# Convert categorical columns into pandas dummies (one-hot encoding)
df_preprocessed = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Output the preprocessed data
output_filename = 'ames_housing_preprocessed.csv'
df_preprocessed.to_csv(output_filename, index=False)
print(f"\nPreprocessed dataset saved to: {output_filename}")
print(f"Final preprocessed DataFrame shape: {df_preprocessed.shape}")

print("---------------------------")
print("Building the model...")
# Initial model: GBR
model = GradientBoostingRegressor(n_estimators=100, random_state=42)
print("Model built")

# Overwrite the dataframe with the preprocessed data
df = pd.read_csv('ames_housing_preprocessed.csv')

# Define features (X, everything but SalePrice) and target (y, SalePrice)
X = df.drop('SalePrice', axis=1)
y = df['SalePrice']

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# Train the model

print(f"Training the model...")
model.fit(X_train, y_train)
print(f"Model trained!")

# Test the model
print(f"Testing the model...")
# Predict on the test set 
y_pred = model.predict(X_test)

print(f"Calculating metrics...")
# 1. Root Mean Squared Error (RMSE)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# 2. R-squared (R²)
r2 = r2_score(y_test, y_pred)

# Output the metrics
print(f"Model metrics:")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R²): {r2:.4f}")

# Optimize the model

print("Setting up cross-validation...")
# Set up K-Fold Cross-Validation
cross_validation = KFold(n_splits=10, shuffle=True, random_state=42)
print("Cross-validation ready")

print("Hyperparameter tuning...")
# Use grid search to tune hyperparameters
param_grid = {
    'n_estimators': [100, 200],  # Number of boosting stages
    'learning_rate': [.05, 0.1], # Contribution of each tree
    'max_depth': [3,4]          # Maximum depth of the individual regression estimators
}

grid_search = GridSearchCV(
    estimator=GradientBoostingRegressor(random_state=42),
    param_grid=param_grid,
    scoring='neg_mean_squared_error', # Maximize negative MSE (Minimize RMSE)
    cv=cross_validation,
    n_jobs=-1,
    verbose=0
)

print("Retraining model...")

grid_search.fit(X_train, y_train)

# Retrieve the best model and its hyperparameters
best_params = grid_search.best_params_
best_gbr_model = grid_search.best_estimator_

# Make final predictions
y_pred_final = best_gbr_model.predict(X_test)

# Calculate the final Root Mean Squared Error (RMSE)
rmse_final = np.sqrt(mean_squared_error(y_test, y_pred_final))
r2_final = r2_score(y_test, y_pred_final)

print("\nFinal Model Metrics:")
print(f"Best Hyperparameters: {best_params}")
print(f"Final Optimized R2: {r2_final:,.2f}")
print(f"Target RMSE Goal: <= $20,000")
print(f"Final Optimized RMSE: ${rmse_final:,.2f}")