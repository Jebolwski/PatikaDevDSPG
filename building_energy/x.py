import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 6)

def load_and_explore():
    data = pd.read_csv("./data.csv")
    print(data.head())
    print(f"\nVeri seti şekli: {data.shape}")
    return data

def detect_and_handle_outliers(data):
    data_clean = data.copy()
    
    Q1 = data_clean.quantile(0.25)
    Q3 = data_clean.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers_mask = ((data_clean < lower_bound) | (data_clean > upper_bound)).any(axis=1)
    print(f"\nAykırı değerler (IQR yöntemi): {outliers_mask.sum()} satır tespit edildi")
    
    for col in data_clean.columns:
        n_outliers = ((data_clean[col] < lower_bound[col]) | (data_clean[col] > upper_bound[col])).sum()
        if n_outliers > 0:
            print(f"  {col}: {n_outliers} aykırı değer")
    
    print("\nAykırı değerler kaldırılıyor...")
    data_clean = data_clean[~outliers_mask]
    print(f"Aykırı değerler kaldırıldıktan sonra satır sayısı: {len(data_clean)} (Kaldırılan: {len(data) - len(data_clean)})")
    
    return data_clean

def prepare_data(data):
    X = data[['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']]
    y1 = data['Y1'] 
    y2 = data['Y2'] 
    
    return X, y1, y2

def split_data(X, y):
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
    
    print(f"\nTrain seti: {len(X_train)} örnek ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Validasyon seti: {len(X_val)} örnek ({len(X_val)/len(X)*100:.1f}%)")
    print(f"Test seti: {len(X_test)} örnek ({len(X_test)/len(X)*100:.1f}%)")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler

def train_and_evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, target_name):
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.1),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'SVR (RBF)': SVR(kernel='rbf', C=100, gamma='scale'),
    }
    
    results = {}
    
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        train_mae = mean_absolute_error(y_train, y_train_pred)
        val_mae = mean_absolute_error(y_val, y_val_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        train_r2 = r2_score(y_train, y_train_pred)
        val_r2 = r2_score(y_val, y_val_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        results[model_name] = {
            'train_rmse': train_rmse,
            'val_rmse': val_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'val_mae': val_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'val_r2': val_r2,
            'test_r2': test_r2,
            'model': model,
            'predictions': y_test_pred
        }
        
        print(f"\n{model_name}:")
        print(f"  Train - RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}")
        print(f"  Val   - RMSE: {val_rmse:.4f}, MAE: {val_mae:.4f}, R²: {val_r2:.4f}")
        print(f"  Test  - RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")
    
    best_model_name = min(results, key=lambda x: results[x]['val_rmse'])
    print(f"\n✓ En iyi model (Validasyon RMSE'sine göre): {best_model_name}")
    print(f"  En iyi validasyon RMSE: {results[best_model_name]['val_rmse']:.4f}")
    print(f"  Test RMSE: {results[best_model_name]['test_rmse']:.4f}")
    
    return results, best_model_name

def show_feature_importance(best_model, target_name):
    if hasattr(best_model, 'feature_importances_'):
        importance = best_model.feature_importances_
        features = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
        
        print(f"\n{target_name} için Öznitelik Önemliliği:")
        for feat, imp in sorted(zip(features, importance), key=lambda x: x[1], reverse=True):
            print(f"  {feat}: {imp:.4f}")

if __name__ == "__main__":
    data = load_and_explore()
    
    data_clean = detect_and_handle_outliers(data)
    
    X, y1, y2 = prepare_data(data_clean)
    
    print("Y1 (İsıtma Yükü) Tahmin Modelleri")
    
    X_train_y1, X_val_y1, X_test_y1, y_train_y1, y_val_y1, y_test_y1, scaler_y1 = split_data(X, y1)
    
    results_y1, best_y1_name = train_and_evaluate_models(
        X_train_y1, X_val_y1, X_test_y1, 
        y_train_y1, y_val_y1, y_test_y1, 
        "Y1 (İsıtma Yükü)"
    )
    
    show_feature_importance(results_y1[best_y1_name]['model'], "Y1 (İsıtma Yükü)")
    
    print("Y2 (Soğutma Yükü) Tahmin Modelleri")
    
    X_train_y2, X_val_y2, X_test_y2, y_train_y2, y_val_y2, y_test_y2, scaler_y2 = split_data(X, y2)
    
    results_y2, best_y2_name = train_and_evaluate_models(
        X_train_y2, X_val_y2, X_test_y2, 
        y_train_y2, y_val_y2, y_test_y2, 
        "Y2 (Soğutma Yükü)"
    )
    
    show_feature_importance(results_y2[best_y2_name]['model'], "Y2 (Soğutma Yükü)")
    
    
    print(f"\nY1 (İsıtma Yükü) için En İyi Model: {best_y1_name}")
    print(f"  Test RMSE: {results_y1[best_y1_name]['test_rmse']:.4f}")
    print(f"  Test R²: {results_y1[best_y1_name]['test_r2']:.4f}")
    
    print(f"\nY2 (Soğutma Yükü) için En İyi Model: {best_y2_name}")
    print(f"  Test RMSE: {results_y2[best_y2_name]['test_rmse']:.4f}")
    print(f"  Test R²: {results_y2[best_y2_name]['test_r2']:.4f}")