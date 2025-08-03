from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import joblib
import os

# Création du dossier models s'il n'existe pas
if not os.path.exists('models'):
    os.makedirs('models')

# Fonction pour générer des données simulées
def generate_synthetic_data(n_samples=1000):
    """
    Génère des données synthétiques pour l'entraînement
    n_samples: nombre d'échantillons à générer
    """
    # Générer des descripteurs moléculaires simulés
    X = np.random.rand(n_samples, 6)  # 6 descripteurs
    # Ajuster les plages de valeurs pour qu'elles soient plus réalistes
    X[:, 0] *= 500  # Poids moléculaire (0-500)
    X[:, 1] = X[:, 1] * 10 - 5  # LogP (-5 to 5)
    X[:, 2] *= 150  # TPSA (0-150)
    X[:, 3] = np.round(X[:, 3] * 10)  # HBA (0-10)
    X[:, 4] = np.round(X[:, 4] * 5)   # HBD (0-5)
    X[:, 5] = np.round(X[:, 5] * 15)  # RotBonds (0-15)
    
    # Générer des labels de toxicité (0: non toxique, 1: toxique)
    y = (np.mean(X, axis=1) > np.mean(X)).astype(int)
    
    return X, y

def train_toxicity_model(X, y, model_name):
    """
    Entraîne et sauvegarde un modèle de toxicité
    """
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Créer et entraîner le modèle
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Évaluer le modèle
    score = model.score(X_test, y_test)
    print(f"Score de précision pour {model_name}: {score:.2f}")
    
    # Sauvegarder le modèle
    if model_name == 'toxic_model':
        joblib.dump(model, f'{model_name}.pkl')
    else:
        joblib.dump(model, f'models/{model_name}.pkl')
    
    return model

# Générer des données synthétiques pour chaque type de toxicité
print("Génération des données...")
X_toxic, y_toxic = generate_synthetic_data(1000)
X_liver, y_liver = generate_synthetic_data(1000)
X_cardio, y_cardio = generate_synthetic_data(1000)

# Entraîner et sauvegarder les modèles
print("\nEntraînement des modèles...")
toxic_model = train_toxicity_model(X_toxic, y_toxic, 'toxic_model')
liver_model = train_toxicity_model(X_liver, y_liver, 'liver_toxicity_model')
cardio_model = train_toxicity_model(X_cardio, y_cardio, 'cardio_toxicity_model')

print("\nModèles sauvegardés avec succès!")
print("Fichiers créés:")
print("- toxic_model.pkl")
print("- models/liver_toxicity_model.pkl")
print("- models/cardio_toxicity_model.pkl")

# Test de chargement des modèles
print("\nTest de chargement des modèles...")
try:
    test_toxic = joblib.load('toxic_model.pkl')
    test_liver = joblib.load('models/liver_toxicity_model.pkl')
    test_cardio = joblib.load('models/cardio_toxicity_model.pkl')
    print("Tous les modèles ont été chargés avec succès!")
except Exception as e:
    print(f"Erreur lors du chargement des modèles: {e}")

# Exemple de prédiction
print("\nTest de prédiction...")
example_molecule = np.array([[
    400,    # Poids moléculaire
    2.5,    # LogP
    90,     # TPSA
    3,      # HBA
    2,      # HBD
    5       # RotBonds
]])

predictions = {
    'Toxicité générale': toxic_model.predict_proba(example_molecule)[0][1],
    'Hépatotoxicité': liver_model.predict_proba(example_molecule)[0][1],
    'Cardiotoxicité': cardio_model.predict_proba(example_molecule)[0][1]
}

print("\nPrédictions pour la molécule exemple:")
for tox_type, prob in predictions.items():
    print(f"{tox_type}: {prob:.2%} de probabilité")