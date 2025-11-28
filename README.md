# 🏥 Système de Prédiction du Diabète - Interface Web Interactive

Application web dynamique pour la prédiction du diabète avec visualisations interactives en temps réel.

## ✨ Fonctionnalités

- **Interface web moderne** avec design responsive
- **Graphiques interactifs dynamiques** :
  - Jauge de probabilité (Gauge Chart)
  - Comparaison des probabilités (Bar Chart)
  - Comparaison avec valeurs normales
  - Profil de risque multifactoriel (Radar Chart)
  - Indicateurs de risque
  - Score de risque global
- **Recommandations personnalisées** basées sur les résultats
- **Analyse des facteurs de risque** en temps réel

## 🚀 Installation

1. **Installer les dépendances** :
```bash
pip install -r requirements.txt
```

2. **Vérifier que les modèles existent** :
   - `models/best_model.pkl`
   - `models/scaler.pkl`
   - `models/feature_names.pkl`

   Si les modèles n'existent pas, exécutez d'abord :
```bash
python scripts/train_model_improved.py
```

## 🎯 Utilisation

1. **Démarrer le serveur Flask** :
```bash
python app.py
```

2. **Ouvrir votre navigateur** et accéder à :
```
http://localhost:5000
```

3. **Remplir le formulaire** avec les données du patient :
   - Nom et prénom
   - Grossesses
   - Glucose (mg/dL)
   - Pression sanguine (mm Hg)
   - Épaisseur de la peau (mm)
   - Insuline (μU/mL)
   - BMI
   - Fonction de pédigree diabète
   - Âge

4. **Cliquer sur "Analyser le patient"** pour voir les résultats et graphiques dynamiques

## 📊 Graphiques Disponibles

- **Jauge de probabilité** : Affiche le risque de diabète de manière visuelle
- **Probabilités de diagnostic** : Comparaison entre diabétique et non-diabétique
- **Comparaison avec valeurs normales** : Graphique en barres comparant les valeurs du patient avec les normes
- **Profil de risque multifactoriel** : Graphique radar montrant tous les facteurs de risque
- **Indicateurs de risque** : Statut des indicateurs principaux (BMI, Pression, Glucose)
- **Score de risque global** : Niveau de risque calculé (Faible/Moyen/Élevé)

## 🛠️ Technologies Utilisées

- **Backend** : Flask (Python)
- **Frontend** : HTML5, CSS3, JavaScript
- **Graphiques** : Chart.js
- **Machine Learning** : scikit-learn, Random Forest, Gradient Boosting, SVM, Logistic Regression

## 📁 Structure du Projet

```
diabetes/
├── app.py                 # Application Flask principale
├── templates/
│   └── index.html        # Interface utilisateur
├── static/
│   ├── css/
│   │   └── style.css     # Styles CSS
│   └── js/
│       └── app.js         # Logique JavaScript et graphiques
├── models/               # Modèles ML sauvegardés
├── scripts/              # Scripts Python
└── data/                 # Données
```

## 🎨 Caractéristiques de l'Interface

- Design moderne avec dégradés et animations
- Responsive (adapté mobile, tablette, desktop)
- Graphiques interactifs qui se mettent à jour en temps réel
- Feedback visuel immédiat
- Recommandations personnalisées basées sur les résultats

## 📝 Notes

- L'application utilise un modèle de machine learning avec une précision de **88.96%**
- Les graphiques sont générés dynamiquement avec Chart.js
- Tous les calculs sont effectués côté serveur pour garantir la précision

## 🔧 Développement

Pour modifier l'interface :
- `templates/index.html` : Structure HTML
- `static/css/style.css` : Styles et design
- `static/js/app.js` : Logique JavaScript et création des graphiques
- `app.py` : API backend et logique de prédiction


