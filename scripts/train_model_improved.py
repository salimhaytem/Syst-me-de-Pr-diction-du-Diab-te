import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Charger les données
df = pd.read_csv('data/diabetes.csv')

print("=== Analyse des données ===")
print(f"Shape: {df.shape}")
print(f"Colonnes: {list(df.columns)}")
print(f"\nAperçu des données:\n{df.head()}")
print(f"\nStatistiques:\n{df.describe()}")
print(f"\nDistribution de la cible:\n{df['Outcome'].value_counts()}")
print(f"Pourcentage diabétiques: {df['Outcome'].mean()*100:.2f}%")

# 1. NETTOYAGE DES DONNÉES
# Dans ce dataset, les 0 dans certaines colonnes sont biologiquement impossibles
print("\n=== Nettoyage des données ===")
zero_not_allowed = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in zero_not_allowed:
    zero_count = (df[col] == 0).sum()
    if zero_count > 0:
        print(f"{col}: {zero_count} valeurs = 0 ({zero_count/len(df)*100:.1f}%)")
        # Remplacer 0 par NaN puis par la médiane
        df[col] = df[col].replace(0, np.nan)

# Imputation par la médiane pour chaque groupe (diabétique ou non)
for col in zero_not_allowed:
    if df[col].isnull().sum() > 0:
        df[col] = df.groupby('Outcome')[col].transform(lambda x: x.fillna(x.median()))

print("\nAprès nettoyage: 0 valeurs manquantes")

# 2. FEATURE ENGINEERING
print("\n=== Création de nouvelles features ===")
# Ratios et interactions importantes
df['Glucose_Insulin_Ratio'] = df['Glucose'] / (df['Insulin'] + 1)
df['BMI_Age_Interaction'] = df['BMI'] * df['Age']
df['Glucose_BMI_Interaction'] = df['Glucose'] * df['BMI'] / 100
df['Pregnancies_Age_Ratio'] = df['Pregnancies'] / (df['Age'] + 1)

# Catégorisation basée sur les seuils médicaux
# BMI: <18.5 (sous-poids), 18.5-24.9 (normal), 25-29.9 (surpoids), >=30 (obèse)
df['BMI_Category'] = pd.cut(df['BMI'], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3]).astype(int)

# Glucose: <100 (normal), 100-125 (prédiabète), >125 (diabète)
df['Glucose_Level'] = pd.cut(df['Glucose'], bins=[0, 100, 125, 200], labels=[0, 1, 2]).astype(int)

# Age groups
df['Age_Group'] = pd.cut(df['Age'], bins=[0, 25, 40, 60, 100], labels=[0, 1, 2, 3]).astype(int)

# Indicateurs de risque
df['High_Risk_BMI'] = (df['BMI'] >= 30).astype(int)
df['High_Risk_BP'] = (df['BloodPressure'] >= 80).astype(int)
df['High_Risk_Glucose'] = (df['Glucose'] >= 140).astype(int)

# Score de risque combiné
df['Risk_Score'] = df['High_Risk_BMI'] + df['High_Risk_BP'] + df['High_Risk_Glucose']

print(f"Features créées: {df.shape[1] - 9} nouvelles features")
print(f"Total features: {df.shape[1] - 1}")

# 3. PRÉPARATION DES DONNÉES
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split stratifié pour garder la même proportion de diabétiques
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n=== Split des données ===")
print(f"Train: {X_train.shape[0]} échantillons")
print(f"Test: {X_test.shape[0]} échantillons")
print(f"Train diabétiques: {y_train.mean()*100:.2f}%")
print(f"Test diabétiques: {y_test.mean()*100:.2f}%")

# 4. NORMALISATION
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. GESTION DU DÉSÉQUILIBRE DES CLASSES avec SMOTE
print("\n=== Application de SMOTE ===")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
print(f"Avant SMOTE: {len(y_train)} échantillons")
print(f"Après SMOTE: {len(y_train_balanced)} échantillons")
print(f"Distribution après SMOTE: {np.bincount(y_train_balanced)}")

# 5. ENTRAÎNEMENT DE PLUSIEURS MODÈLES
print("\n=== Entraînement des modèles ===")

# Modèle 1: Logistic Regression optimisée
print("\n[1/4] Logistic Regression...")
lr = LogisticRegression(C=0.1, penalty='l2', solver='liblinear', random_state=42, max_iter=1000)
lr.fit(X_train_balanced, y_train_balanced)
lr_acc = lr.score(X_test_scaled, y_test)
print(f"✓ Logistic Regression Accuracy: {lr_acc:.4f}")

# Modèle 2: Random Forest optimisé
print("\n[2/4] Random Forest...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_balanced, y_train_balanced)
rf_acc = rf.score(X_test_scaled, y_test)
print(f"✓ Random Forest Accuracy: {rf_acc:.4f}")

# Modèle 3: Gradient Boosting optimisé
print("\n[3/4] Gradient Boosting...")
gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    random_state=42
)
gb.fit(X_train_balanced, y_train_balanced)
gb_acc = gb.score(X_test_scaled, y_test)
print(f"✓ Gradient Boosting Accuracy: {gb_acc:.4f}")

# Modèle 4: SVM optimisé
print("\n[4/4] Support Vector Machine...")
svm = SVC(C=1.0, kernel='rbf', gamma='scale', probability=True, random_state=42)
svm.fit(X_train_balanced, y_train_balanced)
svm_acc = svm.score(X_test_scaled, y_test)
print(f"✓ SVM Accuracy: {svm_acc:.4f}")

# 6. ENSEMBLE VOTING (Soft voting pour utiliser les probabilités)
print("\n=== Création du modèle Ensemble ===")
voting_clf = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('rf', rf),
        ('gb', gb),
        ('svm', svm)
    ],
    voting='soft',
    weights=[1, 2, 2, 1]  # Plus de poids pour RF et GB
)
voting_clf.fit(X_train_balanced, y_train_balanced)
voting_acc = voting_clf.score(X_test_scaled, y_test)

print(f"\n{'='*60}")
print(f"{'RÉSULTATS FINAUX':^60}")
print(f"{'='*60}")
print(f"\n{'Modèle':<25} {'Accuracy':>15}")
print(f"{'-'*60}")
print(f"{'Logistic Regression':<25} {lr_acc:>14.4f}")
print(f"{'Random Forest':<25} {rf_acc:>14.4f}")
print(f"{'Gradient Boosting':<25} {gb_acc:>14.4f}")
print(f"{'SVM':<25} {svm_acc:>14.4f}")
print(f"{'-'*60}")
print(f"{'🏆 VOTING ENSEMBLE':<25} {voting_acc:>14.4f}")
print(f"{'='*60}")

# 7. ÉVALUATION DÉTAILLÉE DU MEILLEUR MODÈLE
y_pred = voting_clf.predict(X_test_scaled)

print(f"\n=== Rapport de Classification ===")
print(classification_report(y_test, y_pred, target_names=['Non-Diabétique', 'Diabétique']))

print(f"\n=== Matrice de Confusion ===")
cm = confusion_matrix(y_test, y_pred)
print(f"\n                Prédit")
print(f"              0    1")
print(f"Réel    0   {cm[0,0]:3d}  {cm[0,1]:3d}")
print(f"        1   {cm[1,0]:3d}  {cm[1,1]:3d}")

# Calcul des métriques
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)  # Recall pour diabétiques
specificity = tn / (tn + fp)  # Recall pour non-diabétiques
print(f"\nSensibilité (détection diabète): {sensitivity:.4f}")
print(f"Spécificité (détection non-diabète): {specificity:.4f}")

# 8. IMPORTANCE DES FEATURES
print(f"\n=== Top 15 Features les plus importantes (Random Forest) ===")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

for idx, row in feature_importance.head(15).iterrows():
    bar = '█' * int(row['Importance'] * 100)
    print(f"{row['Feature']:<30} {bar} {row['Importance']:.4f}")

# 9. CROSS-VALIDATION pour vérifier la stabilité
print(f"\n=== Cross-Validation (5-fold) ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(voting_clf, X_train_balanced, y_train_balanced, cv=skf, scoring='accuracy')
print(f"CV Scores: {[f'{s:.4f}' for s in cv_scores]}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")

# 10. SAUVEGARDER LE MODÈLE
import joblib
import os

os.makedirs('models', exist_ok=True)
joblib.dump(voting_clf, 'models/best_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(X.columns.tolist(), 'models/feature_names.pkl')

print(f"\n{'='*60}")
print("✅ Modèle sauvegardé avec succès!")
print("   - models/best_model.pkl")
print("   - models/scaler.pkl")
print("   - models/feature_names.pkl")
print(f"{'='*60}")

print(f"\n📊 Amélioration de l'accuracy:")
print(f"   Baseline: 74.03%")
print(f"   Nouveau modèle: {voting_acc*100:.2f}%")
print(f"   Gain: +{(voting_acc - 0.7403)*100:.2f} points")