"""
ÉTAPE 3 du projet : Text-to-Text (T2T)
=======================================
Ce fichier prend du texte en entrée et génère du nouveau texte.
On utilise un LLM (Flan-T5) pour créer une réponse à partir de la transcription.
"""

import json
import os

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import config


def creer_dossier_si_besoin(chemin):
    """Crée un dossier s'il n'existe pas encore."""
    if not os.path.exists(chemin):
        os.makedirs(chemin)


def charger_modele_texte():
    """
    Charge le modèle Flan-T5 pour la génération de texte.
    C'est un modèle plus léger qu'un gros LLM, il tourne sur CPU.
    """
    print("[T2T] Chargement du modèle Flan-T5...")

    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.TEXT_MODEL)

    # On met le modèle sur GPU si possible
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    print(f"[T2T] Modèle chargé sur {device}")
    return model, tokenizer, device


def generer_reponse(texte_entree, model=None, tokenizer=None, device=None):
    """
    Génère une réponse / reformulation à partir du texte transcrit.

    Args:
        texte_entree (str): texte obtenu après la transcription STT

    Returns:
        dict: texte d'entrée + texte généré
    """
    print(f"[T2T] Texte reçu : {texte_entree}")

    # Chargement du modèle si nécessaire
    if model is None or tokenizer is None:
        model, tokenizer, device = charger_modele_texte()
    elif device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Flan-T5 fonctionne mieux avec des instructions en anglais
    prompt = f"question: How should I politely respond to: {texte_entree} answer:"

    # Tokenization (conversion texte -> tokens pour le modèle)
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    inputs = inputs.to(device)

    # Génération du texte
    print("[T2T] Génération en cours...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            num_beams=4,
            early_stopping=True,
        )

    # Décodage (tokens -> texte lisible)
    texte_genere = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"[T2T] Texte généré : {texte_genere}")

    return {
        "texte_entree": texte_entree,
        "texte_genere": texte_genere,
        "modele": config.TEXT_MODEL,
        "prompt_utilise": prompt,
    }


def generer_depuis_json(chemin_json, model=None, tokenizer=None, device=None):
    """
    Lit une transcription JSON (sortie du STT) et génère du texte.

    Args:
        chemin_json (str): chemin vers le fichier transcription.json

    Returns:
        dict: résultat de generer_reponse()
    """
    with open(chemin_json, "r", encoding="utf-8") as f:
        donnees = json.load(f)

    texte = donnees.get("texte", "")
    if not texte:
        raise ValueError("Le fichier JSON ne contient pas de texte transcrit")

    return generer_reponse(texte, model, tokenizer, device)


def sauvegarder_texte_genere(donnees, nom_fichier="texte_genere.json"):
    """Sauvegarde le texte généré dans un fichier JSON."""
    creer_dossier_si_besoin(config.OUTPUT_DIR)

    chemin = os.path.join(config.OUTPUT_DIR, nom_fichier)

    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(donnees, f, ensure_ascii=False, indent=4)

    print(f"[T2T] Texte sauvegardé dans : {chemin}")
    return chemin


# --- Test rapide ---
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python text_to_text.py <texte ou chemin_json>")
    else:
        arg = sys.argv[1]

        if arg.endswith(".json"):
            resultat = generer_depuis_json(arg)
        else:
            resultat = generer_reponse(arg)

        sauvegarder_texte_genere(resultat)
