from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# Charger le modèle et le scaler
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Extraire les données du patient
        preg = float(data.get('pregnancies', 0))
        glucose = float(data.get('glucose', 0))
        blood = float(data.get('bloodPressure', 0))
        skin = float(data.get('skinThickness', 0))
        insulin = float(data.get('insulin', 0))
        bmi = float(data.get('bmi', 0))
        dpf = float(data.get('diabetesPedigreeFunction', 0))
        age = float(data.get('age', 0))
        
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
        proba_diabete = float(proba[1])
        proba_sain = float(proba[0])
        
        # Analyse des facteurs de risque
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
        
        # Recommandations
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
        
        # Préparer les données pour les graphiques
        normal_vals = [100, 70, 25, 100, 35]  # Glucose, Pression, BMI, Insuline, Âge
        patient_vals = [glucose, blood, bmi, insulin, age]
        
        # Radar chart data (normalisé)
        radar_categories = ['Glucose', 'BMI', 'Pression', 'Insuline', 'Âge', 'Pédigree']
        radar_values = [
            min(glucose / 200, 1),
            min(bmi / 50, 1),
            min(blood / 120, 1),
            min(insulin / 300, 1),
            min(age / 80, 1),
            min(dpf / 2.5, 1)
        ]
        
        risk_score = int(patient['Risk_Score'].iloc[0])
        risk_indicators = {
            'bmi': int(patient['High_Risk_BMI'].iloc[0]),
            'bp': int(patient['High_Risk_BP'].iloc[0]),
            'glucose': int(patient['High_Risk_Glucose'].iloc[0])
        }
        
        return jsonify({
            'success': True,
            'prediction': int(pred),
            'probability_diabetic': proba_diabete,
            'probability_healthy': proba_sain,
            'diagnosis': 'Diabétique' if pred == 1 else 'Non-Diabétique',
            'risk_factors': risk_factors,
            'recommendations': recommendations,
            'charts': {
                'comparison': {
                    'params': ['Glucose', 'Pression', 'BMI', 'Insuline', 'Âge'],
                    'patient_values': patient_vals,
                    'normal_values': normal_vals
                },
                'radar': {
                    'categories': radar_categories,
                    'values': radar_values
                },
                'risk_score': risk_score,
                'risk_indicators': risk_indicators
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)


