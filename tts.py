"""
ÉTAPE 4 du projet : Text-to-Speech (TTS)
=========================================
Ce fichier prend du texte en entrée et génère un fichier audio.
On utilise le modèle Orpheus (orpheus-3b-0.1-ft) de HuggingFace.
"""

import json
import os
import time
import wave

import config


def creer_dossier_si_besoin(chemin):
    """Crée un dossier s'il n'existe pas encore."""
    if not os.path.exists(chemin):
        os.makedirs(chemin)


def charger_modele_orpheus():
    """
    Charge le modèle Orpheus pour la synthèse vocale.
    Nécessite le package orpheus-speech (Linux + GPU recommandé).

    Si Orpheus ne fonctionne pas (ex: Windows), on bascule sur SpeechT5
    qui est plus léger et tourne sur CPU.
    """
    print("[TTS] Chargement du modèle Orpheus... (peut être long)")

    try:
        from orpheus_tts import OrpheusModel

        model = OrpheusModel(
            model_name=config.ORPHEUS_MODEL,
            max_model_len=2048,
        )
        print("[TTS] Modèle Orpheus chargé !")
        return {"type": "orpheus", "model": model}

    except Exception as e:
        print(f"[TTS] Orpheus indisponible ({e})")
        print("[TTS] Bascule sur MMS-TTS (modèle de secours plus léger)...")
        return charger_modele_mms_tts()


def charger_modele_mms_tts():
    """Modèle TTS de secours, fonctionne sur Windows/CPU sans dataset externe."""
    import torch
    from transformers import AutoTokenizer, VitsModel

    model_name = "facebook/mms-tts-eng"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = VitsModel.from_pretrained(model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    print(f"[TTS] MMS-TTS chargé sur {device}")
    return {
        "type": "mms",
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "sample_rate": model.config.sampling_rate,
    }


def generer_audio(texte, chemin_sortie=None, model=None, voix=None):
    """
    Génère un fichier audio à partir d'un texte.

    Args:
        texte (str): le texte à convertir en parole
        chemin_sortie (str): chemin du fichier .wav de sortie
        model: modèle Orpheus déjà chargé (optionnel)
        voix (str): voix à utiliser (tara, leah, jess, etc.)

    Returns:
        str: chemin du fichier audio créé
    """
    if not texte or texte.strip() == "":
        raise ValueError("Le texte est vide, impossible de générer de l'audio")

    creer_dossier_si_besoin(config.OUTPUT_DIR)

    if chemin_sortie is None:
        chemin_sortie = os.path.join(config.OUTPUT_DIR, "audio_genere.wav")

    if voix is None:
        voix = config.ORPHEUS_VOICE

    print(f"[TTS] Génération audio pour : {texte[:80]}...")
    print(f"[TTS] Voix utilisée : {voix}")

    # Chargement du modèle si pas déjà fait
    if model is None:
        model = charger_modele_orpheus()

    debut = time.monotonic()

    # --- Génération selon le modèle disponible ---
    if isinstance(model, dict) and model.get("type") == "mms":
        # Mode secours : MMS-TTS (Windows / CPU)
        import soundfile as sf
        import torch

        inputs = model["tokenizer"](texte, return_tensors="pt")
        inputs = {k: v.to(model["device"]) for k, v in inputs.items()}

        with torch.no_grad():
            waveform = model["model"](**inputs).waveform

        audio_np = waveform.cpu().squeeze().numpy()
        sf.write(chemin_sortie, audio_np, samplerate=model["sample_rate"])
        duree = len(audio_np) / model["sample_rate"]

    else:
        # Mode principal : Orpheus
        orpheus = model["model"] if isinstance(model, dict) else model

        flux_audio = orpheus.generate_speech(
            prompt=texte,
            voice=voix,
        )

        with wave.open(chemin_sortie, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)

            total_frames = 0
            for morceau in flux_audio:
                nb_frames = len(morceau) // (wf.getsampwidth() * wf.getnchannels())
                total_frames += nb_frames
                wf.writeframes(morceau)

            duree = total_frames / wf.getframerate()

    fin = time.monotonic()
    print(f"[TTS] Audio généré en {fin - debut:.1f}s (durée audio : {duree:.1f}s)")
    print(f"[TTS] Fichier sauvegardé : {chemin_sortie}")

    return chemin_sortie


def generer_depuis_json(chemin_json, model=None):
    """
    Lit un fichier JSON (sortie du T2T) et génère l'audio.

    Args:
        chemin_json (str): chemin vers texte_genere.json

    Returns:
        str: chemin du fichier audio
    """
    with open(chemin_json, "r", encoding="utf-8") as f:
        donnees = json.load(f)

    # On prend le texte généré, sinon le texte d'entrée
    texte = donnees.get("texte_genere") or donnees.get("texte_entree", "")

    if not texte:
        raise ValueError("Pas de texte trouvé dans le JSON")

    return generer_audio(texte, model=model)


def jouer_audio(chemin_audio):
    """
    ÉTAPE 5 (optionnelle) : joue le fichier audio généré.
    Utilise la librairie sounddevice + soundfile.
    """
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        print("[TTS] Installez sounddevice et soundfile pour la lecture audio")
        return

    print(f"[TTS] Lecture de : {chemin_audio}")

    data, samplerate = sf.read(chemin_audio)
    sd.play(data, samplerate)
    sd.wait()  # on attend la fin de la lecture

    print("[TTS] Lecture terminée")


# --- Test rapide ---
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python tts.py <texte ou chemin_json>")
    else:
        arg = sys.argv[1]

        if arg.endswith(".json"):
            chemin = generer_depuis_json(arg)
        else:
            chemin = generer_audio(arg)

        # On joue l'audio directement (optionnel)
        jouer_audio(chemin)
