"""
====================================================
API REST — Reconnaissance d'Émotions (TRILL v3 + MLP)
====================================================
Framework  : FastAPI
Entrées    : Upload fichier audio OU URL distante
Déploiement: Serveur (uvicorn)
====================================================
"""

import os
import io
import uuid
import tempfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import librosa
import joblib
import httpx

import tensorflow as tf
import tensorflow_hub as hub
from tensorflow import keras

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl
from typing import Optional
import uvicorn

# ─────────────────────────────────────────────
# CONFIG — adapte ces chemins à ton serveur
# ─────────────────────────────────────────────
MODEL_PATH   = os.getenv("MODEL_PATH",   "model_trill_emotion_fixed.h5")
SCALER_PATH  = os.getenv("SCALER_PATH",  "scaler_trill.pkl")
CLASSES_PATH = os.getenv("CLASSES_PATH", "label_classes.npy")
TRILL_URL    = "https://tfhub.dev/google/nonsemantic-speech-benchmark/trill/3"
TARGET_SR    = 16000
MAX_FILE_MB  = 25  # taille max upload en Mo

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}

# ─────────────────────────────────────────────
# CHARGEMENT DES ARTEFACTS AU DÉMARRAGE
# ─────────────────────────────────────────────
print("\n🚀 Démarrage de l'API Emotion Recognition...")

for path, label in [(MODEL_PATH, "Modèle"), (SCALER_PATH, "Scaler"), (CLASSES_PATH, "Classes")]:
    if not os.path.exists(path):
        raise RuntimeError(f"❌ {label} introuvable : {path}\n   Entraîne d'abord le modèle (blocs 1-9).")

print("⏳ Chargement de TRILL v3 (peut prendre 1-2 min au premier démarrage)...")
trill_model   = hub.load(TRILL_URL)
model_saved   = keras.models.load_model(MODEL_PATH)
scaler_saved  = joblib.load(SCALER_PATH)
classes_saved = np.load(CLASSES_PATH, allow_pickle=True)

print(f"✅ Tout chargé ! Classes disponibles : {list(classes_saved)}\n")

# ─────────────────────────────────────────────
# APPLICATION FASTAPI
# ─────────────────────────────────────────────
app = FastAPI(
    title="Emotion Recognition API",
    description=(
        "API REST pour la reconnaissance d'émotions vocales.\n\n"
        "**Modèle** : TRILL v3 (Google) + MLP\n"
        "**Dataset** : ERD-MA\n"
        "**Émotions détectées** : " + ", ".join(classes_saved)
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Restreins en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# SCHÉMAS PYDANTIC
# ─────────────────────────────────────────────
class PredictionResult(BaseModel):
    emotion: str
    confidence: float
    probabilities: dict
    filename: Optional[str] = None
    source: str  # "upload" ou "url"

class UrlRequest(BaseModel):
    url: str
    filename: Optional[str] = None

# ─────────────────────────────────────────────
# FONCTIONS UTILITAIRES
# ─────────────────────────────────────────────
def extract_trill_embedding(audio_bytes: bytes) -> np.ndarray:
    """Extrait l'embedding TRILL v3 depuis des bytes audio."""
    with io.BytesIO(audio_bytes) as buf:
        audio, _ = librosa.load(buf, sr=TARGET_SR, mono=True)

    audio_tensor = tf.constant(audio, dtype=tf.float32)
    outputs = trill_model(samples=audio_tensor, sample_rate=tf.constant(TARGET_SR))
    embedding = outputs['embedding'].numpy()          # (T, 512)
    return np.mean(embedding, axis=0)                 # (512,)


def run_prediction(audio_bytes: bytes, filename: str, source: str) -> dict:
    """Pipeline complet : bytes → prédiction."""
    # 1. Vérification extension
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Format non supporté : '{ext}'. Formats acceptés : {ALLOWED_EXTENSIONS}"
        )

    # 2. Vérification taille
    size_mb = len(audio_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"Fichier trop volumineux : {size_mb:.1f} Mo (max {MAX_FILE_MB} Mo)"
        )

    # 3. Extraction TRILL
    try:
        emb = extract_trill_embedding(audio_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Erreur d'extraction audio : {str(e)}")

    # 4. Normalisation + prédiction
    emb_scaled = scaler_saved.transform(emb.reshape(1, -1))
    probs      = model_saved.predict(emb_scaled, verbose=0)[0]
    pred_idx   = int(np.argmax(probs))
    pred_label = str(classes_saved[pred_idx])
    confidence = float(probs[pred_idx])

    prob_dict = {
        str(classes_saved[i]): round(float(probs[i]), 4)
        for i in range(len(classes_saved))
    }

    return {
        "emotion":       pred_label,
        "confidence":    round(confidence, 4),
        "probabilities": prob_dict,
        "filename":      filename,
        "source":        source,
    }

# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/", tags=["Santé"])
def root():
    """Point d'entrée — vérifie que l'API tourne."""
    return {
        "status":  "online",
        "message": "Emotion Recognition API opérationnelle",
        "classes": list(classes_saved),
        "docs":    "/docs",
    }


@app.get("/health", tags=["Santé"])
def health():
    """Health check pour monitoring serveur."""
    return {
        "status":       "healthy",
        "model_loaded": True,
        "trill_loaded": True,
        "classes":      list(classes_saved),
    }


@app.post("/predict/upload", response_model=PredictionResult, tags=["Prédiction"])
async def predict_upload(file: UploadFile = File(...)):
    """
    **Prédiction depuis un fichier audio uploadé.**

    - Formats acceptés : .wav, .mp3, .ogg, .flac, .m4a, .webm
    - Taille max : 25 Mo
    - Retourne : émotion prédite + probabilités par classe
    """
    audio_bytes = await file.read()
    filename    = file.filename or "audio.wav"
    result      = run_prediction(audio_bytes, filename, source="upload")
    return JSONResponse(content=result)


@app.post("/predict/url", response_model=PredictionResult, tags=["Prédiction"])
async def predict_url(request: UrlRequest):
    """
    **Prédiction depuis une URL distante.**

    - L'API télécharge le fichier audio depuis l'URL fournie
    - Mêmes formats et limites que l'upload
    - Retourne : émotion prédite + probabilités par classe

    **Body JSON** :
    ```json
    {
      "url": "https://exemple.com/audio.wav",
      "filename": "audio.wav"
    }
    ```
    """
    url = request.url
    filename = request.filename or url.split("/")[-1].split("?")[0] or "audio.wav"

    # Téléchargement
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            audio_bytes = response.content
    except httpx.TimeoutException:
        raise HTTPException(status_code=408, detail="Timeout : URL inaccessible en 30s")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Erreur HTTP lors du téléchargement : {e.response.status_code}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Impossible de télécharger l'URL : {str(e)}")

    result = run_prediction(audio_bytes, filename, source="url")
    return JSONResponse(content=result)


@app.get("/classes", tags=["Info"])
def get_classes():
    """Retourne la liste des émotions que le modèle peut détecter."""
    return {
        "classes": list(classes_saved),
        "count":   len(classes_saved),
    }


# ─────────────────────────────────────────────
# LANCEMENT DIRECT (développement)
# ─────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,   # Mettre True uniquement en dev local
    )
