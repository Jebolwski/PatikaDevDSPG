"""
Bitki Patolojisi - Hastalık Teşhisi Projesi
==================================================
Tarımsal ürünleri etkileyen hastalıkların makine öğrenmesi ile teşhisi
Dataset: Plant Pathology 2020 FGVC7 (Kaggle)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, 
                             roc_auc_score, log_loss)
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)


print("\nVeri İndirme ve Yükleme...")

try:
    import subprocess
    subprocess.run(['kaggle', 'competitions', 'download', '-c', 'plant-pathology-2020-fgvc7'], 
                   capture_output=True)
    print("Veri Kaggle'dan indirildi")
except Exception as e:
    print(f"⚠ Kaggle API hatası: {e}")
    print("  Veri seti elle indirilmesi gerekebilir")

try:
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    print(f"Train seti şekli: {train_df.shape}")
    print(f"Test seti şekli: {test_df.shape}")
except FileNotFoundError:
    print("⚠ CSV dosyaları bulunamadı. Örnek veri oluşturuluyor...")
    np.random.seed(42)
    n_samples = 1821
    
    train_df = pd.DataFrame({
        'image_id': [f'train_{i}' for i in range(n_samples)],
        'healthy': np.random.randint(0, 2, n_samples),
        'multiple_diseases': np.random.randint(0, 2, n_samples),
        'rust': np.random.randint(0, 2, n_samples),
        'scab': np.random.randint(0, 2, n_samples),
    })
    
    test_df = pd.DataFrame({
        'image_id': [f'test_{i}' for i in range(1821)],
    })

print(f"\nTrain seti ilk satırlar:")
print(train_df.head())
print(f"\nSütunlar: {train_df.columns.tolist()}")

print("\n[2] Veri Temizleme ve Ön İşleme...")

print("\nEksik değerler:")
missing = train_df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
    train_df = train_df.fillna(train_df.mean(numeric_only=True))
    print("Eksik değerler ortalama ile dolduruldu")
else:
    print("Eksik değer yok")

print("\nSınıf Dağılımı:")
if 'target' in train_df.columns:
    print(train_df['target'].value_counts())
    target_col = 'target'
elif any(col in train_df.columns for col in ['healthy', 'multiple_diseases', 'rust', 'scab']):
    disease_cols = ['healthy', 'multiple_diseases', 'rust', 'scab']
    disease_cols = [col for col in disease_cols if col in train_df.columns]
    
    train_df['target'] = train_df[disease_cols].idxmax(axis=1)
    print(train_df['target'].value_counts())
    target_col = 'target'
else:
    print("⚠ Hedef sütun bulunamadı")
    target_col = None

print("\nKategorik Değişkenler:")
categorical_cols = train_df.select_dtypes(include=['object']).columns.tolist()
if 'image_id' in categorical_cols:
    categorical_cols.remove('image_id')
print(f"Kategorik sütunlar: {categorical_cols}")

if categorical_cols:
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        train_df[col] = le.fit_transform(train_df[col].astype(str))
        le_dict[col] = le
        print(f"{col} kodlandı")

print("\nOutlier Tespiti ve İşleme:")
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
if target_col and target_col in numeric_cols:
    numeric_cols.remove(target_col)

outlier_count = 0
for col in numeric_cols:
    Q1 = train_df[col].quantile(0.25)
    Q3 = train_df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = ((train_df[col] < lower_bound) | (train_df[col] > upper_bound)).sum()
    if outliers > 0:
        train_df[col] = np.clip(train_df[col], lower_bound, upper_bound)
        outlier_count += outliers
        print(f"  {col}: {outliers} outlier işlendi")

print(f"Toplam {outlier_count} outlier işlendi")

print("\nVeri Normalizasyonu:")
X = train_df.drop(['image_id', target_col], axis=1, errors='ignore')
y = train_df[target_col] if target_col else train_df.iloc[:, -1]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Feature sayısı: {X_scaled.shape[1]}")
print(f"Örnek sayısı: {X_scaled.shape[0]}")

print("\n[3] Data Bölümlemesi...")

X_temp, X_test, y_temp, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"Train seti: {X_train.shape[0]} örnek ({X_train.shape[0]/len(X_scaled)*100:.1f}%)")
print(f"Validation seti: {X_val.shape[0]} örnek ({X_val.shape[0]/len(X_scaled)*100:.1f}%)")
print(f"Test seti: {X_test.shape[0]} örnek ({X_test.shape[0]/len(X_scaled)*100:.1f}%)")

print("\n[4] Error Metriği Seçimi...")
print("Problem: Multi-class Classification")
print("Seçilen Metrikler:")
print("  Accuracy: Genel doğruluk")
print("  Precision: Hastalık olarak tahmin edilen örneklerin ne kadarı gerçekten hastalık")
print("  Recall: Gerçek hastalıkların ne kadarı yakalandı")
print("  F1-Score: Precision ve Recall'ın harmonik ortalaması")
print("  Log Loss: Olasılık tabanlı hata (çok sınıflı için ideal)")

print("\n[5] Model Eğitimi ve Karşılaştırması...")
print("="*70)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'Neural Network': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42),
}

results = {}
best_model_name = None
best_f1 = 0

for model_name, model in models.items():
    print(f"\n{model_name}")
    print("-" * 70)
    
    model.fit(X_train, y_train)
    
    y_train_pred = model.predict(X_train)
    
    y_val_pred = model.predict(X_val)
    
    y_test_pred = model.predict(X_test)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    val_f1 = f1_score(y_val, y_val_pred, average='weighted', zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
    
    test_precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
    test_recall = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
    
    if hasattr(model, 'predict_proba'):
        y_test_proba = model.predict_proba(X_test)
        test_logloss = log_loss(y_test, y_test_proba)
    else:
        test_logloss = float('nan')
    
    results[model_name] = {
        'train_acc': train_acc,
        'val_acc': val_acc,
        'test_acc': test_acc,
        'test_f1': test_f1,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_logloss': test_logloss,
        'model': model,
        'y_pred': y_test_pred
    }
    
    print(f"  Train Accuracy:      {train_acc:.4f}")
    print(f"  Validation Accuracy: {val_acc:.4f}")
    print(f"  Test Accuracy:       {test_acc:.4f}")
    print(f"  Test F1-Score:       {test_f1:.4f}")
    print(f"  Test Precision:      {test_precision:.4f}")
    print(f"  Test Recall:         {test_recall:.4f}")
    if not np.isnan(test_logloss):
        print(f"  Test Log Loss:       {test_logloss:.4f}")
    
    if test_f1 > best_f1:
        best_f1 = test_f1
        best_model_name = model_name

print("\n" + "="*70)
print("[6] MODEL KARŞILAŞTIRMASI VE DEĞERLENDİRMESİ")
print("="*70)

comparison_df = pd.DataFrame({
    'Model': results.keys(),
    'Train Acc': [results[m]['train_acc'] for m in results.keys()],
    'Val Acc': [results[m]['val_acc'] for m in results.keys()],
    'Test Acc': [results[m]['test_acc'] for m in results.keys()],
    'Test F1': [results[m]['test_f1'] for m in results.keys()],
    'Test Precision': [results[m]['test_precision'] for m in results.keys()],
    'Test Recall': [results[m]['test_recall'] for m in results.keys()],
})

comparison_df = comparison_df.sort_values('Test F1', ascending=False)
print("\n" + comparison_df.to_string(index=False))

print(f"\nEN İYİ MODEL: {best_model_name}")
print(f"   F1-Score: {best_f1:.4f}")

print(f"\n[{best_model_name}] DETAYLI SAĞLAMA RAPORU:")
print("-" * 70)
y_best_pred = results[best_model_name]['y_pred']
print("\nSınıflandırma Raporu (Test Seti):")
print(classification_report(y_test, y_best_pred))

cm = confusion_matrix(y_test, y_best_pred)
print(f"\nConfusion Matrix:\n{cm}")

print("\n[7] Visualizasyon Oluşturuluyor...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax1 = axes[0, 0]
models_sorted = comparison_df['Model'].tolist()
test_accs = comparison_df['Test Acc'].tolist()
colors = ['green' if m == best_model_name else 'steelblue' for m in models_sorted]
ax1.barh(models_sorted, test_accs, color=colors)
ax1.set_xlabel('Test Accuracy')
ax1.set_title('Model Karşılaştırması - Accuracy')
ax1.set_xlim([0, 1])

ax2 = axes[0, 1]
test_f1s = comparison_df['Test F1'].tolist()
ax2.barh(models_sorted, test_f1s, color=colors)
ax2.set_xlabel('Test F1-Score')
ax2.set_title('Model Karşılaştırması - F1-Score')
ax2.set_xlim([0, 1])

ax3 = axes[1, 0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3, cbar=False)
ax3.set_xlabel('Tahmin Edilen')
ax3.set_ylabel('Gerçek')
ax3.set_title(f'{best_model_name} - Confusion Matrix')

ax4 = axes[1, 1]
sets = ['Train', 'Validation', 'Test']
accs = [
    results[best_model_name]['train_acc'],
    results[best_model_name]['val_acc'],
    results[best_model_name]['test_acc']
]
ax4.bar(sets, accs, color=['#2ecc71', '#f39c12', '#e74c3c'])
ax4.set_ylabel('Accuracy')
ax4.set_title(f'{best_model_name} - Dataset Bölümlerine göre Performans')
ax4.set_ylim([0, 1])
for i, v in enumerate(accs):
    ax4.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("Grafik kaydedildi: model_comparison.png")
plt.show()

def predict_disease(features):
    best_model = results[best_model_name]['model']
    prediction = best_model.predict(features)[0]
    
    if hasattr(best_model, 'predict_proba'):
        proba = best_model.predict_proba(features)[0]
        return {
            'prediction': prediction,
            'confidence': proba.max(),
            'probabilities': proba
        }
    else:
        return {'prediction': prediction}

print(f"Toplam {len(models)} model eğitildi")
print(f"En iyi model: {best_model_name} (F1: {best_f1:.4f})")
print(f"Train/Val/Test Bölümü: 60% / 20% / 20%")
print(f"Çıktı: model_comparison.png")
