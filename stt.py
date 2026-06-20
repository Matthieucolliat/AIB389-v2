"""
ÉTAPE 2 du projet : Speech-to-Text (STT)
=========================================
Ce fichier prend un fichier audio en entrée et renvoie le texte transcrit.
On utilise le modèle Whisper (whisper-large-v3) de HuggingFace.
"""

import json
import os

import numpy as np
import soundfile as sf
import torch
from transformers import pipeline

import config


def creer_dossier_si_besoin(chemin):
    """Crée un dossier s'il n'existe pas encore."""
    if not os.path.exists(chemin):
        os.makedirs(chemin)
        print(f"[STT] Dossier créé : {chemin}")


def charger_fichier_audio(chemin_audio):
    """
    Lit le fichier audio et le convertit pour Whisper.
    On utilise soundfile pour éviter d'installer ffmpeg.
    Whisper attend de l'audio mono à 16 000 Hz.
    """
    print("[STT] Lecture du fichier audio...")

    audio, sample_rate = sf.read(chemin_audio)

    # Si stéréo, on moyenne les 2 canaux pour avoir du mono
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Whisper fonctionne mieux à 16 kHz
    if sample_rate != 16000:
        import librosa

        print(f"[STT] Rééchantillonnage {sample_rate} Hz -> 16000 Hz")
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000

    return {
        "array": audio.astype(np.float32),
        "sampling_rate": sample_rate,
    }


def charger_modele_whisper():
    """
    Charge le pipeline Whisper pour la reconnaissance vocale.
    On utilise le GPU si disponible, sinon le CPU.
    """
    print("[STT] Chargement du modèle Whisper... (ça peut prendre du temps la 1ère fois)")

    # Détection du device (GPU ou CPU)
    if torch.cuda.is_available():
        device = "cuda:0"
        dtype = torch.float16
        print("[STT] GPU détecté, on utilise CUDA")
    else:
        device = "cpu"
        dtype = torch.float32
        print("[STT] Pas de GPU, on utilise le CPU (plus lent)")

    # Création du pipeline de reconnaissance vocale
    pipe = pipeline(
        "automatic-speech-recognition",
        model=config.WHISPER_MODEL,
        torch_dtype=dtype,
        device=device,
    )

    print("[STT] Modèle Whisper chargé avec succès !")
    return pipe


def transcrire_audio(chemin_audio, pipe=None):
    """
    Transcrit un fichier audio en texte.

    Args:
        chemin_audio (str): chemin vers le fichier audio (.wav, .mp3, etc.)
        pipe: pipeline Whisper déjà chargé (optionnel)

    Returns:
        dict: dictionnaire avec le texte et le chemin du fichier source
    """
    # Vérification que le fichier existe
    if not os.path.exists(chemin_audio):
        raise FileNotFoundError(f"Fichier audio introuvable : {chemin_audio}")

    print(f"[STT] Transcription de : {chemin_audio}")

    # Chargement du modèle si pas déjà fait
    if pipe is None:
        pipe = charger_modele_whisper()

    # On lit l'audio nous-mêmes (pas besoin de ffmpeg comme ça)
    entree_audio = charger_fichier_audio(chemin_audio)

    # Transcription
    resultat = pipe(entree_audio)

    texte = resultat["text"]
    print(f"[STT] Texte transcrit : {texte}")

    return {
        "fichier_source": chemin_audio,
        "texte": texte,
        "modele": config.WHISPER_MODEL,
    }


def sauvegarder_transcription(donnees, nom_fichier="transcription.json"):
    """
    Sauvegarde la transcription dans un fichier JSON.

    Args:
        donnees (dict): résultat de transcrire_audio()
        nom_fichier (str): nom du fichier JSON de sortie

    Returns:
        str: chemin du fichier JSON créé
    """
    creer_dossier_si_besoin(config.OUTPUT_DIR)

    chemin_json = os.path.join(config.OUTPUT_DIR, nom_fichier)

    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump(donnees, f, ensure_ascii=False, indent=4)

    print(f"[STT] Transcription sauvegardée dans : {chemin_json}")
    return chemin_json


# --- Test rapide si on lance ce fichier directement ---
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python stt.py <chemin_vers_fichier_audio>")
        print("Exemple : python stt.py audio/input/test.wav")
    else:
        chemin = sys.argv[1]
        resultat = transcrire_audio(chemin)
        sauvegarder_transcription(resultat)
