from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import joblib

# Exemple de données d'entraînement
X = np.array([[500, 5.0, 60], [200, 2.5, 30], [100, 1.0, 10], [150, 3.5, 45], [300, 4.5, 50], [50, 1.5, 15]])
y = np.array([1, 0, 0, 1, 0, 0])  # 1: toxique, 0: non toxique

# Séparation des données en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraîner un modèle GradientBoosting
model = GradientBoostingClassifier()
model.fit(X_train, y_train)

# Évaluation du modèle
y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred)}')

# Sauvegarder le modèle
joblib.dump(model, 'toxic_model_gb.pkl')
