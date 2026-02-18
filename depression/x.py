import numpy as np
import pandas as pd
import os
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')


def extract_features_from_activity(csv_file):
    try:
        df = pd.read_csv(csv_file)
        
        if 'activity' not in df.columns or len(df) == 0:
            return None
            
        activity = df['activity'].values
        
        features = {
            'mean_activity': np.mean(activity),
            'std_activity': np.std(activity),
            'min_activity': np.min(activity),
            'max_activity': np.max(activity),
            'median_activity': np.median(activity),
            'var_activity': np.var(activity),
            'range_activity': np.max(activity) - np.min(activity),
            'q25_activity': np.percentile(activity, 25),
            'q75_activity': np.percentile(activity, 75),
            'iqr_activity': np.percentile(activity, 75) - np.percentile(activity, 25),
            'skewness': pd.Series(activity).skew(),
            'kurtosis': pd.Series(activity).kurtosis(),
            'non_zero_count': np.count_nonzero(activity),
            'zero_percentage': (np.sum(activity == 0) / len(activity)) * 100,
        }
        
        return features
    except Exception as e:
        print(f"Hata - {csv_file}: {e}")
        return None


def load_and_extract_data():
    print("\n1. ADIM: VERİ YÜKLEME VE ÖZELLİK ÇIKARMA")
    
    data_dir = "./data"
    scores_df = pd.read_csv(os.path.join(data_dir, "scores.csv"))
    
    print(f"\nScores verisi şekli: {scores_df.shape}")
    print(f"İlk 5 satır:\n{scores_df.head()}")
    print(f"\nExik değerler:\n{scores_df.isnull().sum()}")
    
    all_features = []
    all_labels = []
    all_ids = []
    
    condition_files = sorted(glob.glob(os.path.join(data_dir, "condition", "*.csv")))
    
    for csv_file in condition_files:
        features = extract_features_from_activity(csv_file)
        if features is not None:
            filename = Path(csv_file).stem
            all_features.append(features)
            all_labels.append(1)
            all_ids.append(filename)
    
    
    control_files = sorted(glob.glob(os.path.join(data_dir, "control", "*.csv")))
    
    for csv_file in control_files:
        features = extract_features_from_activity(csv_file)
        if features is not None:
            filename = Path(csv_file).stem 
            all_features.append(features)
            all_labels.append(0) 
            all_ids.append(filename)
    
    
    X = pd.DataFrame(all_features)
    y = np.array(all_labels)
    
    print(f"\nÖzelliklerin şekli: {X.shape}")
    print(f"Sınıf dağılımı - Depresyon: {np.sum(y==1)}, Sağlıklı: {np.sum(y==0)}")
    print(f"\nÖzelliklerin özeti:\n{X.describe()}")
    
    return X, y, all_ids, scores_df


def detect_and_handle_outliers(X, y, ids):
    print("\n2. ADIM: AYKIRI DEĞERLERİ TESPIT VE KALDIRMA")
    
    X_clean = X.copy()
    
    Q1 = X_clean.quantile(0.25)
    Q3 = X_clean.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers_mask = ((X_clean < lower_bound) | (X_clean > upper_bound)).any(axis=1)
    
    print(f"\nAykırı değerler (IQR yöntemi): {outliers_mask.sum()} satır")
    
    for col in X_clean.columns:
        n_outliers = ((X_clean[col] < lower_bound[col]) | (X_clean[col] > upper_bound[col])).sum()
        if n_outliers > 0:
            print(f"  {col}: {n_outliers} aykırı değer")
    
    print("\nAykırı değerler kaldırılıyor...")
    X_clean = X_clean[~outliers_mask]
    y_clean = y[~outliers_mask]
    
    if isinstance(outliers_mask, pd.Series):
        ids_clean = [ids[i] for i in range(len(ids)) if not outliers_mask.iloc[i]]
    else:
        ids_clean = [ids[i] for i in range(len(ids)) if not outliers_mask[i]]
    
    print(f"Aykırı değerler kaldırıldıktan sonra: {len(X_clean)} örnek (Kaldırılan: {len(X) - len(X_clean)})")
    
    return X_clean, y_clean, ids_clean



def handle_missing_values(X):
    print("\n3. ADIM: EKSIK DEĞERLERİ İŞLEME")
    
    missing_count = X.isnull().sum()
    print(f"\nExik değer sayısı:\n{missing_count[missing_count > 0]}")
    
    X_filled = X.fillna(X.mean())
    
    print(f"→ Eksik değerler ortalama ile dolduruldu")
    
    return X_filled



def split_data(X, y):

    print("\n4. ADIM: TRAIN-VALIDATION-TEST BÖLME")
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )
    
    print(f"\nTrain seti: {len(X_train)} örnek ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  - Depresyon: {np.sum(y_train==1)}, Sağlıklı: {np.sum(y_train==0)}")
    
    print(f"\nValidasyon seti: {len(X_val)} örnek ({len(X_val)/len(X)*100:.1f}%)")
    print(f"  - Depresyon: {np.sum(y_val==1)}, Sağlıklı: {np.sum(y_val==0)}")
    
    print(f"\nTest seti: {len(X_test)} örnek ({len(X_test)/len(X)*100:.1f}%)")
    print(f"  - Depresyon: {np.sum(y_test==1)}, Sağlıklı: {np.sum(y_test==0)}")
    
    print("\n")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler


def train_and_evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    
    print("5. ADIM: MODELLERI EĞITME VE DEĞERLENDİRME")
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=42),
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{model_name}")
        
        model.fit(X_train, y_train)
        
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)
        
        if hasattr(model, 'predict_proba'):
            y_train_proba = model.predict_proba(X_train)[:, 1]
            y_val_proba = model.predict_proba(X_val)[:, 1]
            y_test_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_train_proba = model.decision_function(X_train)
            y_val_proba = model.decision_function(X_val)
            y_test_proba = model.decision_function(X_test)
        
        train_acc = accuracy_score(y_train, y_train_pred)
        val_acc = accuracy_score(y_val, y_val_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        
        train_f1 = f1_score(y_train, y_train_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        
        train_recall = recall_score(y_train, y_train_pred)
        val_recall = recall_score(y_val, y_val_pred)
        test_recall = recall_score(y_test, y_test_pred)
        
        train_precision = precision_score(y_train, y_train_pred)
        val_precision = precision_score(y_val, y_val_pred)
        test_precision = precision_score(y_test, y_test_pred)
        
        train_roc_auc = roc_auc_score(y_train, y_train_proba)
        val_roc_auc = roc_auc_score(y_val, y_val_proba)
        test_roc_auc = roc_auc_score(y_test, y_test_proba)
        
        results[model_name] = {
            'train_acc': train_acc,
            'val_acc': val_acc,
            'test_acc': test_acc,
            'train_f1': train_f1,
            'val_f1': val_f1,
            'test_f1': test_f1,
            'train_recall': train_recall,
            'val_recall': val_recall,
            'test_recall': test_recall,
            'train_precision': train_precision,
            'val_precision': val_precision,
            'test_precision': test_precision,
            'train_roc_auc': train_roc_auc,
            'val_roc_auc': val_roc_auc,
            'test_roc_auc': test_roc_auc,
            'model': model,
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba
        }
        
        print(f"  Train - Accuracy: {train_acc:.4f}, F1: {train_f1:.4f}, ROC-AUC: {train_roc_auc:.4f}")
        print(f"  Val   - Accuracy: {val_acc:.4f}, F1: {val_f1:.4f}, ROC-AUC: {val_roc_auc:.4f}")
        print(f"  Test  - Accuracy: {test_acc:.4f}, F1: {test_f1:.4f}, ROC-AUC: {test_roc_auc:.4f}")
    
    best_model_name = max(results, key=lambda x: results[x]['val_f1'])
    
    print(f"  EN İYİ MODEL (Validasyon F1-Score'una göre): {best_model_name}")
    print(f"  Validasyon F1: {results[best_model_name]['val_f1']:.4f}")
    print(f"  Test F1: {results[best_model_name]['test_f1']:.4f}")
    print(f"  Test Accuracy: {results[best_model_name]['test_acc']:.4f}")
    print(f"  Test Recall: {results[best_model_name]['test_recall']:.4f}")
    print(f"  Test Precision: {results[best_model_name]['test_precision']:.4f}")
    print(f"  Test ROC-AUC: {results[best_model_name]['test_roc_auc']:.4f}")
    
    return results, best_model_name, y_test



def show_feature_importance(best_model, feature_names):
    if hasattr(best_model, 'feature_importances_'):
        importance = best_model.feature_importances_
        
        print(f"\nÖznitelik Önemliliği (En önemli ilk 10):")
        features_importance = sorted(
            zip(feature_names, importance), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        for i, (feat, imp) in enumerate(features_importance[:10], 1):
            print(f"  {i}. {feat}: {imp:.4f}")



def print_classification_report(best_model_name, results, y_test):
    print(f"DETAYLI SINIFLAMA RAPORU - {best_model_name}")
    
    y_pred = results[best_model_name]['y_test_pred']
    
    print("\nSınıflandırma Metrikleri:")
    print(classification_report(y_test, y_pred, target_names=['Sağlıklı', 'Depresyonlu']))
    
    print("\nKonfüzyon Matrisi:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"\nTrue Negative: {cm[0, 0]}")
    print(f"False Positive: {cm[0, 1]}")
    print(f"False Negative: {cm[1, 0]}")
    print(f"True Positive: {cm[1, 1]}")



if __name__ == "__main__":
    print("DEPRESYONDETEKSİYON SİSTEMİ - MAKİNE ÖĞRENMESİ MODELİ")
    
    X, y, ids, scores_df = load_and_extract_data()
    
    X_clean, y_clean, ids_clean = detect_and_handle_outliers(X, y, ids)
    
    X_filled = handle_missing_values(X_clean)
    
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = split_data(X_filled, y_clean)
    
    results, best_model_name, y_test_original = train_and_evaluate_models(
        X_train, X_val, X_test, y_train, y_val, y_test
    )
    
    show_feature_importance(results[best_model_name]['model'], X_filled.columns)
    
    print_classification_report(best_model_name, results, y_test)
    
    
    print("Tüm Modellerin Test Performansı (F1-Score):")
    for model_name in sorted(results.keys(), key=lambda x: results[x]['test_f1'], reverse=True):
        print(f"  {model_name}: {results[model_name]['test_f1']:.4f}")
    
    print(f"\nSeçilen Model: {best_model_name}")
    print(f"Test Doğruluğu (Accuracy): {results[best_model_name]['test_acc']:.2%}")
    print(f"Test F1-Score: {results[best_model_name]['test_f1']:.4f}")
    print(f"Test ROC-AUC: {results[best_model_name]['test_roc_auc']:.4f}")
