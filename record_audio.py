"""
ÉTAPE 1 du projet : Récupération de l'audio
==============================================
Ce fichier permet d'enregistrer l'audio depuis le microphone
et de le sauvegarder dans un fichier .wav utilisable par le STT.
"""

import os
import time

import numpy as np
import sounddevice as sd
import soundfile as sf

import config


def creer_dossier_si_besoin(chemin):
    """Crée un dossier s'il n'existe pas encore."""
    if not os.path.exists(chemin):
        os.makedirs(chemin)
        print(f"[RECORD] Dossier créé : {chemin}")


def enregistrer_micro(duree=None, chemin_sortie=None):
    """
    Enregistre l'audio du microphone et sauvegarde un fichier .wav.

    Args:
        duree (int): durée de l'enregistrement en secondes
        chemin_sortie (str): chemin du fichier .wav à créer

    Returns:
        str: chemin du fichier audio enregistré
    """
    if duree is None:
        duree = config.RECORD_DURATION

    creer_dossier_si_besoin(config.AUDIO_RECORD_DIR)

    if chemin_sortie is None:
        # Nom de fichier avec timestamp pour ne pas écraser les anciens
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        chemin_sortie = os.path.join(
            config.AUDIO_RECORD_DIR,
            f"enregistrement_{timestamp}.wav",
        )

    print(f"[RECORD] Enregistrement de {duree} secondes...")
    print("[RECORD] Parlez maintenant dans le micro !")

    # Enregistrement avec sounddevice
    # On enregistre en mono à 16000 Hz (format compatible Whisper)
    enregistrement = sd.rec(
        int(duree * config.RECORD_SAMPLE_RATE),
        samplerate=config.RECORD_SAMPLE_RATE,
        channels=1,
        dtype=np.float32,
    )

    # On attend la fin de l'enregistrement
    sd.wait()

    # Sauvegarde en fichier WAV
    sf.write(chemin_sortie, enregistrement, config.RECORD_SAMPLE_RATE)

    print(f"[RECORD] Enregistrement terminé !")
    print(f"[RECORD] Fichier sauvegardé : {chemin_sortie}")

    return chemin_sortie


def lister_peripheriques():
    """Affiche la liste des périphériques audio disponibles."""
    print("[RECORD] Périphériques audio disponibles :")
    print(sd.query_devices())


# --- Test rapide ---
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        lister_peripheriques()
    else:
        duree = int(sys.argv[1]) if len(sys.argv) > 1 else config.RECORD_DURATION
        chemin = enregistrer_micro(duree=duree)
        print(f"\nVous pouvez maintenant lancer : python stt.py \"{chemin}\"")
