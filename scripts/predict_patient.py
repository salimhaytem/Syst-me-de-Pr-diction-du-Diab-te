import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Configuration du style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Charger le modèle amélioré
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

print("="*60)
print("🏥 SYSTÈME DE PRÉDICTION DU DIABÈTE (Accuracy: 88.96%)")
print("="*60)

nom = input("\nNom du patient: ")
prenom = input("Prénom du patient: ")

print("\n📝 Saisir les données médicales:")
preg = float(input("  Grossesses: "))
glucose = float(input("  Glucose (mg/dL): "))
blood = float(input("  Pression sanguine (mm Hg): "))
skin = float(input("  Épaisseur peau (mm): "))
insulin = float(input("  Insuline (μU/mL): "))
bmi = float(input("  BMI: "))
dpf = float(input("  Fonction de pédigree diabète: "))
age = float(input("  Âge: "))

# Créer le DataFrame
patient = pd.DataFrame([[
    preg, glucose, blood, skin, insulin, bmi, dpf, age
]], columns=["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"])

# Preprocessing
zero_not_allowed = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
medians = {'Glucose': 117, 'BloodPressure': 72, 'SkinThickness': 23, 'Insulin': 125, 'BMI': 32}

for col in zero_not_allowed:
    if patient[col].iloc[0] == 0:
        patient[col] = medians[col]

# Feature Engineering
patient['Glucose_Insulin_Ratio'] = patient['Glucose'] / (patient['Insulin'] + 1)
patient['BMI_Age_Interaction'] = patient['BMI'] * patient['Age']
patient['Glucose_BMI_Interaction'] = patient['Glucose'] * patient['BMI'] / 100
patient['Pregnancies_Age_Ratio'] = patient['Pregnancies'] / (patient['Age'] + 1)
patient['BMI_Category'] = pd.cut(patient['BMI'], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3]).astype(int)
patient['Glucose_Level'] = pd.cut(patient['Glucose'], bins=[0, 100, 125, 200], labels=[0, 1, 2]).astype(int)
patient['Age_Group'] = pd.cut(patient['Age'], bins=[0, 25, 40, 60, 100], labels=[0, 1, 2, 3]).astype(int)
patient['High_Risk_BMI'] = (patient['BMI'] >= 30).astype(int)
patient['High_Risk_BP'] = (patient['BloodPressure'] >= 80).astype(int)
patient['High_Risk_Glucose'] = (patient['Glucose'] >= 140).astype(int)
patient['Risk_Score'] = patient['High_Risk_BMI'] + patient['High_Risk_BP'] + patient['High_Risk_Glucose']

# Prédiction
patient_scaled = scaler.transform(patient)
pred = model.predict(patient_scaled)[0]
proba = model.predict_proba(patient_scaled)[0]
proba_diabete = proba[1]
proba_sain = proba[0]

# Affichage console
print("\n" + "="*60)
print(f"🔮 RÉSULTAT POUR {nom.upper()} {prenom.upper()}")
print("="*60)

if pred == 1:
    print(f"\n  ⚠️  DIAGNOSTIC: DIABÉTIQUE")
    print(f"  Probabilité: {proba_diabete*100:.2f}%")
else:
    print(f"\n  ✅ DIAGNOSTIC: NON-DIABÉTIQUE")
    print(f"  Probabilité: {proba_sain*100:.2f}%")

# Analyse des facteurs
risk_factors = []
if glucose >= 140:
    risk_factors.append(f"Glucose élevé ({glucose} mg/dL)")
if bmi >= 30:
    risk_factors.append(f"BMI élevé ({bmi})")
if blood >= 80:
    risk_factors.append(f"Pression sanguine élevée ({blood} mm Hg)")
if insulin >= 180:
    risk_factors.append(f"Insuline élevée ({insulin} μU/mL)")
if age >= 45:
    risk_factors.append(f"Âge à risque ({age} ans)")

print(f"\n  📊 Facteurs de risque: {len(risk_factors)}")
for factor in risk_factors:
    print(f"    • {factor}")

print("="*60)

# ============= VISUALISATIONS COMPLÈTES =============
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. JAUGE DE PROBABILITÉ (grande)
ax1 = fig.add_subplot(gs[0, :2])
theta = np.linspace(0, np.pi, 100)
radius = 1

# Fond de la jauge
ax1.plot(radius * np.cos(theta), radius * np.sin(theta), 'lightgray', linewidth=20, alpha=0.3)

# Zones de couleur
green_theta = theta[theta <= np.pi * 0.4]
yellow_theta = theta[(theta > np.pi * 0.4) & (theta <= np.pi * 0.6)]
red_theta = theta[theta > np.pi * 0.6]

ax1.plot(radius * np.cos(green_theta), radius * np.sin(green_theta), 'green', linewidth=20, alpha=0.7)
ax1.plot(radius * np.cos(yellow_theta), radius * np.sin(yellow_theta), 'orange', linewidth=20, alpha=0.7)
ax1.plot(radius * np.cos(red_theta), radius * np.sin(red_theta), 'red', linewidth=20, alpha=0.7)

# Aiguille
angle = np.pi * (1 - proba_diabete)
ax1.arrow(0, 0, 0.7*np.cos(angle), 0.7*np.sin(angle), 
         head_width=0.1, head_length=0.1, fc='black', ec='black', linewidth=3)

ax1.text(0, -0.3, f'{proba_diabete*100:.1f}%', 
        ha='center', va='center', fontsize=32, fontweight='bold')
ax1.text(0, -0.5, 'Risque de diabète', 
        ha='center', va='center', fontsize=14, style='italic')

ax1.set_xlim(-1.3, 1.3)
ax1.set_ylim(-0.7, 1.3)
ax1.axis('off')
ax1.set_title(f'Évaluation globale - {nom} {prenom}', fontsize=16, fontweight='bold', pad=20)

# 2. COMPARAISON DES PROBABILITÉS
ax2 = fig.add_subplot(gs[0, 2])
categories = ['Non-Diabétique', 'Diabétique']
values = [proba_sain, proba_diabete]
colors = ['#2ecc71' if proba_sain > proba_diabete else '#e74c3c',
          '#e74c3c' if proba_diabete > proba_sain else '#2ecc71']

bars = ax2.barh(categories, values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
for i, (bar, val) in enumerate(zip(bars, values)):
    ax2.text(val + 0.02, i, f'{val*100:.1f}%', va='center', fontweight='bold', fontsize=11)

ax2.set_xlim(0, 1)
ax2.set_xlabel('Probabilité', fontsize=11, fontweight='bold')
ax2.set_title('Probabilités de diagnostic', fontsize=12, fontweight='bold')
ax2.grid(axis='x', alpha=0.3)

# 3. COMPARAISON AVEC VALEURS NORMALES
ax3 = fig.add_subplot(gs[1, 0])
params = ['Glucose', 'Pression', 'BMI', 'Insuline', 'Âge']
patient_vals = [glucose, blood, bmi, insulin, age]
normal_vals = [100, 70, 25, 100, 35]  # Valeurs normales moyennes
max_vals = [200, 120, 50, 300, 80]

x = np.arange(len(params))
width = 0.35

bars1 = ax3.bar(x - width/2, patient_vals, width, label='Patient', alpha=0.8, color='steelblue')
bars2 = ax3.bar(x + width/2, normal_vals, width, label='Normal', alpha=0.8, color='lightgreen')

ax3.set_ylabel('Valeur', fontsize=11, fontweight='bold')
ax3.set_title('Comparaison avec valeurs normales', fontsize=12, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(params, rotation=15, ha='right')
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# Ajouter des indicateurs de dépassement
for i, (p_val, n_val) in enumerate(zip(patient_vals, normal_vals)):
    if p_val > n_val * 1.2:  # 20% au-dessus de la normale
        ax3.text(i - width/2, p_val + 5, '⚠️', ha='center', fontsize=12)

# 4. RADAR CHART DES FACTEURS DE RISQUE
ax4 = fig.add_subplot(gs[1, 1], projection='polar')
categories_radar = ['Glucose', 'BMI', 'Pression', 'Insuline', 'Âge', 'Pédigree']
values_normalized = [
    min(glucose / 200, 1),
    min(bmi / 50, 1),
    min(blood / 120, 1),
    min(insulin / 300, 1),
    min(age / 80, 1),
    min(dpf / 2.5, 1)
]

angles = np.linspace(0, 2 * np.pi, len(categories_radar), endpoint=False).tolist()
values_normalized += values_normalized[:1]
angles += angles[:1]

ax4.plot(angles, values_normalized, 'o-', linewidth=2, color='red', alpha=0.7)
ax4.fill(angles, values_normalized, alpha=0.25, color='red')
ax4.set_xticks(angles[:-1])
ax4.set_xticklabels(categories_radar, size=10)
ax4.set_ylim(0, 1)
ax4.set_title('Profil de risque multifactoriel', fontsize=12, fontweight='bold', pad=20)
ax4.grid(True)

# 5. INDICATEURS DE RISQUE
ax5 = fig.add_subplot(gs[1, 2])
risk_categories = ['BMI\nÉlevé', 'Pression\nÉlevée', 'Glucose\nÉlevé']
risk_status = [
    patient['High_Risk_BMI'].iloc[0],
    patient['High_Risk_BP'].iloc[0],
    patient['High_Risk_Glucose'].iloc[0]
]
colors_risk = ['red' if r == 1 else 'green' for r in risk_status]

bars = ax5.bar(risk_categories, risk_status, color=colors_risk, alpha=0.7, edgecolor='black', linewidth=2)
for bar, status in zip(bars, risk_status):
    emoji = '✗' if status == 1 else '✓'
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2, 
            emoji, ha='center', va='center', fontsize=30, fontweight='bold')

ax5.set_ylim(0, 1.2)
ax5.set_ylabel('Statut', fontsize=11, fontweight='bold')
ax5.set_title('Indicateurs de risque', fontsize=12, fontweight='bold')
ax5.set_yticks([0, 1])
ax5.set_yticklabels(['Normal', 'Élevé'])
ax5.grid(axis='y', alpha=0.3)

# 6. SCORE DE RISQUE GLOBAL
ax6 = fig.add_subplot(gs[2, 0])
risk_score = patient['Risk_Score'].iloc[0]
total_score = 3

# Créer des barres horizontales pour chaque niveau de risque
levels = ['Faible\n(0-1)', 'Moyen\n(2)', 'Élevé\n(3)']
level_colors = ['green', 'orange', 'red']

for i, (level, color) in enumerate(zip(levels, level_colors)):
    alpha = 0.9 if (i == 0 and risk_score <= 1) or (i == 1 and risk_score == 2) or (i == 2 and risk_score == 3) else 0.3
    rect = Rectangle((i, 0), 1, 1, facecolor=color, alpha=alpha, edgecolor='black', linewidth=2)
    ax6.add_patch(rect)
    ax6.text(i + 0.5, 0.5, level, ha='center', va='center', fontsize=11, fontweight='bold')

ax6.set_xlim(0, 3)
ax6.set_ylim(0, 1)
ax6.set_title(f'Niveau de risque global: {risk_score}/3', fontsize=12, fontweight='bold')
ax6.axis('off')

# 7. RECOMMANDATIONS
ax7 = fig.add_subplot(gs[2, 1:])
ax7.axis('off')

recommendations = []
if pred == 1:
    recommendations.append("🔴 URGENT: Consulter un médecin rapidement")
    recommendations.append("📋 Réaliser des examens complémentaires")
    recommendations.append("💊 Envisager un traitement médical")
if glucose >= 140:
    recommendations.append("🍎 Réduire la consommation de sucres")
if bmi >= 30:
    recommendations.append("🏃 Augmenter l'activité physique")
    recommendations.append("🥗 Adopter une alimentation équilibrée")
if blood >= 80:
    recommendations.append("🧂 Réduire la consommation de sel")
if age >= 45:
    recommendations.append("📅 Dépistage régulier recommandé")

if not recommendations:
    recommendations.append("✅ Continuer un mode de vie sain")
    recommendations.append("📅 Dépistage tous les 3 ans")

title_text = "🎯 RECOMMANDATIONS PERSONNALISÉES"
ax7.text(0.5, 0.95, title_text, ha='center', va='top', fontsize=14, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

y_pos = 0.85
for i, rec in enumerate(recommendations):
    ax7.text(0.05, y_pos - i*0.12, f"{i+1}. {rec}", ha='left', va='top', fontsize=11,
            wrap=True, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle(f'RAPPORT COMPLET DE DIAGNOSTIC - {nom.upper()} {prenom.upper()}', 
            fontsize=18, fontweight='bold', y=0.98)

plt.savefig(f'rapport_complet_{nom}_{prenom}.png', dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n📊 Rapport complet sauvegardé: rapport_complet_{nom}_{prenom}.png")
plt.show()

print(f"\n✅ Analyse terminée pour {nom} {prenom}")