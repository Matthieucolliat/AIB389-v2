"""
Fichier de configuration du projet AIB389.
On met les paramètres importants ici pour ne pas les répéter partout.
"""

import os

# Correction SSL (doit être importé avant transformers/huggingface)
import fix_ssl  # noqa: F401

# --- Chemins des dossiers ---
# Dossier racine du projet
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dossier où on met les fichiers audio d'entrée
AUDIO_INPUT_DIR = os.path.join(BASE_DIR, "audio", "input")

# Dossier où on sauvegarde les enregistrements du micro
AUDIO_RECORD_DIR = os.path.join(BASE_DIR, "audio", "recordings")

# Dossier de sortie (transcriptions JSON, texte, audio généré)
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# --- Modèles HuggingFace ---
# Modèle Speech-to-Text (Whisper)
WHISPER_MODEL = "openai/whisper-large-v3"

# Modèle Text-to-Text (petit modèle T5, fonctionne sur CPU)
# Il sert à générer une réponse / reformuler le texte transcrit
TEXT_MODEL = "google/flan-t5-base"

# Modèle Text-to-Speech (Orpheus)
# C'est le modèle demandé dans le sujet
ORPHEUS_MODEL = "canopylabs/orpheus-3b-0.1-ft"

# Voix disponible pour Orpheus (tara est la voix par défaut recommandée)
ORPHEUS_VOICE = "tara"

# --- Paramètres audio ---
# Fréquence d'échantillonnage pour l'enregistrement micro (en Hz)
RECORD_SAMPLE_RATE = 16000

# Durée max d'enregistrement micro (en secondes)
RECORD_DURATION = 10
