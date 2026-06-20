# Projet AIB389 — Découverte de modèles d'IA locaux multimodaux (Audio et Texte)

Pipeline complet : **Audio → Texte (STT) → Texte (LLM) → Audio (TTS)**

---

## Description du projet

Ce projet permet de manipuler de l'audio et du texte avec des modèles d'IA locaux :

| Étape | Nom | Modèle utilisé | Fichier |
|-------|-----|----------------|---------|
| 1 | Récupération audio | Micro ou fichier | `record_audio.py` |
| 2 | Speech-to-Text (STT) | Whisper large-v3 | `stt.py` |
| 3 | Text-to-Text (T2T) | Flan-T5 | `text_to_text.py` |
| 4 | Text-to-Speech (TTS) | Orpheus 3B | `tts.py` |
| 5 | Lecture audio *(optionnel)* | sounddevice | `tts.py` |
| 6 | API REST *(optionnel)* | FastAPI | `api.py` |

Le script principal `main.py` enchaîne toutes les étapes automatiquement.

---

## Prérequis

- **Python 3.10+**
- **GPU NVIDIA** recommandé (CUDA) pour Whisper large-v3 et Orpheus
- Environ **16 Go de RAM** minimum
- Connexion internet pour le **premier lancement** (téléchargement des modèles HuggingFace)

---

## Installation

### 1. Cloner le projet

```bash
git clone https://github.com/Matthieucolliat/AIB389-v2.git
cd AIB389-v2
```

### 2. Créer un environnement virtuel

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / Mac
source venv/bin/activate
```

### 3. Installer PyTorch

Allez sur [pytorch.org](https://pytorch.org) et choisissez la commande adaptée à votre système.

Exemple avec CUDA :

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Exemple CPU uniquement :

```bash
pip install torch torchaudio
```

### 4. Installer les dépendances

```bash
pip install -r requirements.txt
```

> **Note :** Le package `orpheus-speech` nécessite `vllm` qui fonctionne surtout sous Linux avec GPU.  
> Si Orpheus ne s'installe pas sur Windows, consultez la section [Dépannage](#dépannage).

---

## Structure du projet

```
AIB389-v2/
├── main.py              # Script principal (pipeline complet)
├── stt.py               # Étape 2 : Speech-to-Text
├── text_to_text.py      # Étape 3 : Text-to-Text
├── tts.py               # Étape 4 : Text-to-Speech
├── record_audio.py      # Étape 1 : Enregistrement micro
├── api.py               # Étape 6 : API FastAPI (optionnel)
├── config.py            # Configuration (modèles, chemins)
├── requirements.txt     # Dépendances Python
├── audio/
│   ├── input/           # Fichiers audio à traiter
│   └── recordings/      # Enregistrements du micro
└── output/              # Résultats (JSON + WAV généré)
```

---

## Utilisation

### Pipeline complet avec un fichier audio

Placez votre fichier audio dans `audio/input/` puis lancez :

```bash
python main.py audio/input/mon_audio.wav
```

Avec lecture automatique de l'audio généré :

```bash
python main.py audio/input/mon_audio.wav --jouer
```

### Enregistrer depuis le micro

```bash
python main.py --micro
```

Enregistrer 5 secondes puis lancer le pipeline :

```bash
python main.py --micro --duree 5 --jouer
```

### Lancer chaque étape séparément

```bash
# Étape 1 : Enregistrer au micro (10 secondes par défaut)
python record_audio.py 10

# Étape 2 : Transcrire un audio
python stt.py audio/input/mon_audio.wav

# Étape 3 : Générer du texte à partir de la transcription
python text_to_text.py output/transcription.json

# Étape 4 : Générer un audio à partir du texte
python tts.py output/texte_genere.json
```

### API FastAPI (optionnel)

```bash
uvicorn api:app --reload
```

Ouvrez [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) pour tester l'API.

Endpoints disponibles :

- `POST /transcrire` — envoie un fichier audio, reçoit la transcription JSON
- `POST /pipeline` — pipeline complet STT → T2T → TTS
- `GET /audio/{nom_fichier}` — télécharge un fichier audio généré

---

## Fonctionnement détaillé

### Étape 1 — Récupération audio

Deux options :
- **Fichier audio** : placez un `.wav`, `.mp3` ou `.flac` dans `audio/input/`
- **Microphone** : `record_audio.py` enregistre et sauvegarde un `.wav` à 16 kHz (format compatible Whisper)

### Étape 2 — Speech-to-Text (Whisper)

Le modèle [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) transcrit l'audio en texte.

Résultat sauvegardé dans `output/transcription.json` :

```json
{
    "fichier_source": "audio/input/mon_audio.wav",
    "texte": "Bonjour, ceci est un test.",
    "modele": "openai/whisper-large-v3"
}
```

### Étape 3 — Text-to-Text (Flan-T5)

Le modèle [`google/flan-t5-base`](https://huggingface.co/google/flan-t5-base) génère une réponse au texte transcrit.

Résultat dans `output/texte_genere.json` :

```json
{
    "texte_entree": "Bonjour, ceci est un test.",
    "texte_genere": "Bonjour ! Je suis prêt à vous aider.",
    "modele": "google/flan-t5-base"
}
```

### Étape 4 — Text-to-Speech (Orpheus)

Le modèle [`canopylabs/orpheus-3b-0.1-ft`](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) génère un fichier audio `.wav` à partir du texte.

> **Note :** Si Orpheus n'est pas disponible (Windows sans GPU), le script bascule automatiquement sur **MMS-TTS** (`facebook/mms-tts-eng`) comme modèle de secours.

Fichier de sortie : `output/audio_genere.wav`

### Étape 5 — Lecture audio (optionnel)

Si l'option `--jouer` est activée, le script lit l'audio généré via `sounddevice`.

---

## Configuration

Les paramètres sont dans `config.py` :

```python
WHISPER_MODEL = "openai/whisper-large-v3"
TEXT_MODEL = "google/flan-t5-base"
ORPHEUS_MODEL = "canopylabs/orpheus-3b-0.1-ft"
ORPHEUS_VOICE = "tara"  # voix : tara, leah, jess, leo, dan, mia, zac, zoe
```

---

## Dépannage

| Problème | Solution |
|----------|----------|
| Modèle trop lent sur CPU | Utilisez un GPU ou remplacez `whisper-large-v3` par `openai/whisper-small` dans `config.py` |
| Erreur SSL / `CERTIFICATE_VERIFY_FAILED` | Problème réseau école ou antivirus. Le projet active un mode secours automatiquement. Sinon : `$env:AIB389_DISABLE_SSL_VERIFY="1"` puis relancer |
| Pas de micro détecté | Lancez `python record_audio.py --list` pour voir les périphériques |
| Fichier audio non trouvé | Vérifiez le chemin et les formats supportés (.wav recommandé, .mp3 peut nécessiter ffmpeg) |
| Erreur `ffmpeg was not found` | Utilisez un fichier `.wav` ou installez ffmpeg : `winget install ffmpeg` |
| Manque de mémoire (OOM) | Fermez les autres applications ou utilisez des modèles plus petits |

---

## Auteur

Projet réalisé dans le cadre du cours **AIB389** — École 89.

Repository : [https://github.com/Matthieucolliat/AIB389-v2](https://github.com/Matthieucolliat/AIB389-v2)
