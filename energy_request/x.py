import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

energy_df = pd.read_csv('energy_dataset.csv')
weather_df = pd.read_csv('weather_features.csv')

print(f"Energy: {energy_df.shape}")
print(f"Weather: {weather_df.shape}")

energy_df['time'] = pd.to_datetime(energy_df['time'], utc=True)
weather_df['time'] = pd.to_datetime(weather_df['dt_iso'], utc=True)

weather_numeric = weather_df.select_dtypes(include=[np.number]).columns.tolist()
weather_df_agg = weather_df.groupby('time')[weather_numeric].mean().reset_index()

df = pd.merge(energy_df, weather_df_agg, on='time', how='inner')
print(f"Merged: {df.shape}")

missing_pct = df.isnull().sum() / len(df) * 100
high_missing = missing_pct[missing_pct > 50]
df = df.drop(columns=high_missing.index)

print(f"After dropping high-missing cols: {df.shape}")

for col in df.columns:
    if df[col].dtype == 'object' and col != 'time':
        df[col] = pd.to_numeric(df[col], errors='coerce')

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

Q1 = df[numeric_cols].quantile(0.25)
Q3 = df[numeric_cols].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

for col in numeric_cols:
    df[col] = np.clip(df[col], lower[col], upper[col])

df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

print(f"Processed: {df.shape}")

target_col = 'price day ahead'
if target_col not in df.columns:
    target_col = 'price actual'

df = df.dropna(subset=[target_col])

feature_cols = [col for col in numeric_cols if col != target_col and col != 'price actual' and 'price' not in col.lower()]
feature_cols = [col for col in feature_cols if col in df.columns]

df_clean = df[feature_cols + [target_col]].dropna()
X = df_clean[feature_cols].values
y = df_clean[target_col].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_temp, X_test, y_temp, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
print(f"Features: {X_scaled.shape[1]}")

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.1, max_iter=5000),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf'),
    'Neural Network': MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42),
}

results = {}
best_model_name = None
best_rmse = float('inf')

for model_name, model in models.items():
    model.fit(X_train, y_train)
    
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    results[model_name] = {
        'train_rmse': train_rmse,
        'val_rmse': val_rmse,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'model': model,
        'y_pred': y_test_pred
    }
    
    print(f"{model_name:20} | Train: {train_rmse:.3f} | Val: {val_rmse:.3f} | Test: {test_rmse:.3f} | R2: {test_r2:.4f}")
    
    if test_rmse < best_rmse:
        best_rmse = test_rmse
        best_model_name = model_name

print(f"\nBest Model: {best_model_name} (RMSE: {best_rmse:.3f})")

comparison_df = pd.DataFrame({
    'Model': results.keys(),
    'Train RMSE': [results[m]['train_rmse'] for m in results.keys()],
    'Val RMSE': [results[m]['val_rmse'] for m in results.keys()],
    'Test RMSE': [results[m]['test_rmse'] for m in results.keys()],
    'Test MAE': [results[m]['test_mae'] for m in results.keys()],
    'Test R2': [results[m]['test_r2'] for m in results.keys()],
})

comparison_df = comparison_df.sort_values('Test RMSE')
print("\n" + comparison_df.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

models_sorted = comparison_df['Model'].tolist()
test_rmses = comparison_df['Test RMSE'].tolist()
colors = ['green' if m == best_model_name else 'steelblue' for m in models_sorted]

ax1 = axes[0, 0]
ax1.barh(models_sorted, test_rmses, color=colors)
ax1.set_xlabel('Test RMSE')
ax1.set_title(f'Model Comparison - {target_col}')

ax2 = axes[0, 1]
test_r2s = comparison_df['Test R2'].tolist()
ax2.barh(models_sorted, test_r2s, color=colors)
ax2.set_xlabel('Test R2 Score')
ax2.set_title('Model Comparison - R2 Score')

ax3 = axes[1, 0]
sets = ['Train', 'Validation', 'Test']
rmses = [
    results[best_model_name]['train_rmse'],
    results[best_model_name]['val_rmse'],
    results[best_model_name]['test_rmse']
]
ax3.bar(sets, rmses, color=['#2ecc71', '#f39c12', '#e74c3c'])
ax3.set_ylabel('RMSE')
ax3.set_title(f'{best_model_name} - Dataset Performance')

ax4 = axes[1, 1]
y_best_pred = results[best_model_name]['y_pred']
ax4.scatter(y_test, y_best_pred, alpha=0.5)
ax4.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax4.set_xlabel('Actual Price')
ax4.set_ylabel('Predicted Price')
ax4.set_title(f'{best_model_name} - Actual vs Predicted')

plt.tight_layout()
plt.savefig('energy_models.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved: energy_models.png")

print("\n✅ Project Complete")
