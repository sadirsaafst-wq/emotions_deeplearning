# fix_model.py
"""
Reconstruit le modèle au format Keras 2.13 à partir de l'ancien fichier .h5
À exécuter UNE SEULE FOIS dans l'environnement emotion_api
"""
import numpy as np
import h5py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OLD_MODEL = "model_trill_emotion.h5"
NEW_MODEL = "model_trill_emotion_fixed.h5"
CLASSES   = "label_classes.npy"

# 1. Récupérer le nombre de classes
classes = np.load(CLASSES, allow_pickle=True)
n_classes = len(classes)
print(f"Classes : {list(classes)} ({n_classes})")

# 2. Reconstruire l'architecture identique au Bloc 7
model = keras.Sequential([
    layers.Input(shape=(512,)),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(n_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 3. Charger les poids depuis l'ancien fichier
try:
    model.load_weights(OLD_MODEL, by_name=False, skip_mismatch=False)
    print("✅ Poids chargés directement")
except Exception as e:
    print(f"⚠️  Chargement direct échoué : {e}")
    print("Tentative avec by_name=True...")
    model.load_weights(OLD_MODEL, by_name=True, skip_mismatch=True)

# 4. Sauvegarder au nouveau format
model.save(NEW_MODEL)
print(f"✅ Modèle sauvegardé : {NEW_MODEL}")

# 5. Test rapide
test_input = np.random.randn(1, 512).astype(np.float32)
output = model.predict(test_input, verbose=0)
print(f"Test prediction shape: {output.shape}")
print(f"Probabilities sum: {output.sum():.4f}")