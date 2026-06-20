"""
ÉTAPE 6 (optionnelle) : API FastAPI
======================================
Permet d'envoyer un fichier audio via HTTP et de récupérer
la transcription, le texte généré et l'audio de réponse.

Lancer avec : uvicorn api:app --reload
Puis ouvrir : http://127.0.0.1:8000/docs
"""

import os
import shutil
import tempfile

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse

import config
import stt
import text_to_text
import tts

# Création de l'application FastAPI
app = FastAPI(
    title="AIB389 - API Audio/Texte",
    description="API pour transcrire un audio, générer du texte et créer un audio de réponse",
    version="1.0.0",
)

# Variables globales pour garder les modèles en mémoire
# (évite de recharger à chaque requête)
_modele_whisper = None
_modele_t2t = None
_tokenizer = None
_device = None
_modele_orpheus = None


def charger_tous_les_modeles():
    """Charge tous les modèles une seule fois au démarrage."""
    global _modele_whisper, _modele_t2t, _tokenizer, _device, _modele_orpheus

    print("[API] Chargement des modèles...")

    _modele_whisper = stt.charger_modele_whisper()
    _modele_t2t, _tokenizer, _device = text_to_text.charger_modele_texte()
    _modele_orpheus = tts.charger_modele_orpheus()

    print("[API] Tous les modèles sont prêts !")


@app.on_event("startup")
def au_demarrage():
    """Fonction appelée quand l'API démarre."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.AUDIO_INPUT_DIR, exist_ok=True)
    charger_tous_les_modeles()


@app.get("/")
def accueil():
    """Page d'accueil de l'API."""
    return {
        "message": "API AIB389 - Audio/Texte",
        "endpoints": {
            "POST /transcrire": "Envoie un fichier audio, reçois la transcription",
            "POST /pipeline": "Envoie un audio, reçois transcription + texte + audio",
            "GET /docs": "Documentation interactive Swagger",
        },
    }


@app.post("/transcrire")
async def endpoint_transcrire(fichier: UploadFile = File(...)):
    """
    Endpoint STT seul : transcrit un fichier audio en texte.
    """
    if not fichier.filename:
        raise HTTPException(status_code=400, detail="Aucun fichier envoyé")

    # Sauvegarde temporaire du fichier uploadé
    chemin_temp = os.path.join(config.AUDIO_INPUT_DIR, fichier.filename)
    with open(chemin_temp, "wb") as f:
        shutil.copyfileobj(fichier.file, f)

    try:
        resultat = stt.transcrire_audio(chemin_temp, pipe=_modele_whisper)
        return resultat
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/pipeline")
async def endpoint_pipeline(fichier: UploadFile = File(...)):
    """
    Endpoint complet : STT -> T2T -> TTS.
    Retourne les résultats textuels + le fichier audio généré.
    """
    if not fichier.filename:
        raise HTTPException(status_code=400, detail="Aucun fichier envoyé")

    chemin_temp = os.path.join(config.AUDIO_INPUT_DIR, fichier.filename)
    with open(chemin_temp, "wb") as f:
        shutil.copyfileobj(fichier.file, f)

    try:
        # Étape STT
        resultat_stt = stt.transcrire_audio(chemin_temp, pipe=_modele_whisper)

        # Étape T2T
        resultat_t2t = text_to_text.generer_reponse(
            resultat_stt["texte"],
            model=_modele_t2t,
            tokenizer=_tokenizer,
            device=_device,
        )

        # Étape TTS
        chemin_audio = tts.generer_audio(
            resultat_t2t["texte_genere"],
            model=_modele_orpheus,
        )

        return {
            "transcription": resultat_stt,
            "texte_genere": resultat_t2t,
            "audio_genere": chemin_audio,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/audio/{nom_fichier}")
def telecharger_audio(nom_fichier: str):
    """Permet de télécharger un fichier audio généré."""
    chemin = os.path.join(config.OUTPUT_DIR, nom_fichier)

    if not os.path.exists(chemin):
        raise HTTPException(status_code=404, detail="Fichier audio introuvable")

    return FileResponse(chemin, media_type="audio/wav", filename=nom_fichier)
