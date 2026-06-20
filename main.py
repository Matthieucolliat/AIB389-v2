"""
Projet AIB389 - Pipeline Audio/Texte complet
=============================================
Ce script enchaîne les 4 étapes du projet :
  1. Récupération audio (fichier ou micro)
  2. Speech-to-Text (Whisper)
  3. Text-to-Text (Flan-T5)
  4. Text-to-Speech (Orpheus)
  5. Lecture audio (optionnel)

Usage :
  python main.py audio/input/mon_fichier.wav
  python main.py --micro              (enregistre puis traite)
  python main.py --micro --duree 5    (enregistre 5 secondes)
"""

import argparse
import os
import sys

import config
import record_audio
import stt
import text_to_text
import tts


def creer_dossiers():
    """Crée tous les dossiers nécessaires au projet."""
    for dossier in [config.AUDIO_INPUT_DIR, config.AUDIO_RECORD_DIR, config.OUTPUT_DIR]:
        if not os.path.exists(dossier):
            os.makedirs(dossier)


def pipeline_complet(chemin_audio, jouer=False):
    """
    Lance le pipeline complet STT -> T2T -> TTS.

    Args:
        chemin_audio (str): chemin vers le fichier audio d'entrée
        jouer (bool): si True, joue l'audio généré à la fin
    """
    print("=" * 60)
    print("  PROJET AIB389 - Pipeline Audio/Texte")
    print("=" * 60)

    # --- ÉTAPE 1 : Vérification de l'audio ---
    print("\n>>> ÉTAPE 1 : Fichier audio d'entrée")
    print(f"    Fichier : {chemin_audio}")

    if not os.path.exists(chemin_audio):
        print(f"ERREUR : le fichier {chemin_audio} n'existe pas !")
        sys.exit(1)

    # --- ÉTAPE 2 : Speech-to-Text ---
    print("\n>>> ÉTAPE 2 : Speech-to-Text (Whisper)")
    pipe_whisper = stt.charger_modele_whisper()
    resultat_stt = stt.transcrire_audio(chemin_audio, pipe=pipe_whisper)
    chemin_json_stt = stt.sauvegarder_transcription(resultat_stt)

    # --- ÉTAPE 3 : Text-to-Text ---
    print("\n>>> ÉTAPE 3 : Text-to-Text (Flan-T5)")
    model_t2t, tokenizer, device = text_to_text.charger_modele_texte()
    resultat_t2t = text_to_text.generer_reponse(
        resultat_stt["texte"],
        model=model_t2t,
        tokenizer=tokenizer,
        device=device,
    )
    chemin_json_t2t = text_to_text.sauvegarder_texte_genere(resultat_t2t)

    # --- ÉTAPE 4 : Text-to-Speech ---
    print("\n>>> ÉTAPE 4 : Text-to-Speech (Orpheus)")
    model_orpheus = tts.charger_modele_orpheus()
    chemin_audio_sortie = tts.generer_audio(
        resultat_t2t["texte_genere"],
        model=model_orpheus,
    )

    # --- ÉTAPE 5 (optionnelle) : Lecture audio ---
    if jouer:
        print("\n>>> ÉTAPE 5 : Lecture de l'audio généré")
        tts.jouer_audio(chemin_audio_sortie)

    # --- Résumé final ---
    print("\n" + "=" * 60)
    print("  PIPELINE TERMINÉ !")
    print("=" * 60)
    print(f"  Transcription  : {chemin_json_stt}")
    print(f"  Texte généré   : {chemin_json_t2t}")
    print(f"  Audio généré   : {chemin_audio_sortie}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline AIB389 : Audio -> Texte -> Texte -> Audio"
    )

    parser.add_argument(
        "fichier_audio",
        nargs="?",
        help="Chemin vers le fichier audio à traiter",
    )
    parser.add_argument(
        "--micro",
        action="store_true",
        help="Enregistrer depuis le micro au lieu d'utiliser un fichier",
    )
    parser.add_argument(
        "--duree",
        type=int,
        default=config.RECORD_DURATION,
        help=f"Durée d'enregistrement micro en secondes (défaut: {config.RECORD_DURATION})",
    )
    parser.add_argument(
        "--jouer",
        action="store_true",
        help="Jouer l'audio généré à la fin (étape 5 optionnelle)",
    )

    args = parser.parse_args()

    creer_dossiers()

    # Détermination du fichier audio d'entrée
    if args.micro:
        print("Mode micro activé : enregistrement en cours...")
        chemin_audio = record_audio.enregistrer_micro(duree=args.duree)
    elif args.fichier_audio:
        chemin_audio = args.fichier_audio
    else:
        parser.print_help()
        print("\nExemples :")
        print("  python main.py audio/input/test.wav")
        print("  python main.py --micro --jouer")
        sys.exit(0)

    pipeline_complet(chemin_audio, jouer=args.jouer)


if __name__ == "__main__":
    main()
