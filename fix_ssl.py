"""
Correction SSL pour HuggingFace
================================
Sur certains réseaux (école, entreprise, antivirus), Python ne arrive pas
à vérifier les certificats HTTPS de HuggingFace.

Ce fichier configure automatiquement une solution de secours.
"""

import os
import ssl


def configurer_ssl():
    """
    Configure les certificats SSL pour les téléchargements HuggingFace.
    Si ça ne marche pas, désactive la vérification SSL (mode secours).
    """
    # On force l'utilisation de certifi (paquet de certificats)
    try:
        import certifi

        chemin_cert = certifi.where()
        os.environ["SSL_CERT_FILE"] = chemin_cert
        os.environ["REQUESTS_CA_BUNDLE"] = chemin_cert
        print(f"[SSL] Certificats configurés : {chemin_cert}")
    except ImportError:
        print("[SSL] certifi non installé, on continue sans")

    # Si l'utilisateur force le mode sans vérif SSL
    if os.environ.get("AIB389_DISABLE_SSL_VERIFY", "").lower() in ("1", "true", "yes"):
        _activer_mode_sans_ssl()
        return

    # Test rapide : est-ce que HuggingFace est accessible ?
    if _ssl_fonctionne():
        print("[SSL] Connexion HTTPS OK")
        return

    # Sinon on active le mode secours
    print("[SSL] Problème de certificat détecté (réseau école / antivirus ?)")
    print("[SSL] Activation du mode secours (SSL verify=False pour HuggingFace)")
    _activer_mode_sans_ssl()


def _ssl_fonctionne():
    """Teste si on peut se connecter à HuggingFace en HTTPS."""
    try:
        import urllib.request

        ctx = ssl.create_default_context()
        urllib.request.urlopen("https://huggingface.co", timeout=8, context=ctx)
        return True
    except Exception:
        return False


def _activer_mode_sans_ssl():
    """Désactive la vérification SSL pour huggingface_hub uniquement."""
    try:
        import httpx
        from huggingface_hub.utils._http import set_client_factory

        def creer_client_sans_verif():
            return httpx.Client(
                verify=False,
                follow_redirects=True,
                timeout=None,
            )

        set_client_factory(creer_client_sans_verif)
        print("[SSL] Mode secours activé pour HuggingFace")

    except Exception as e:
        print(f"[SSL] Impossible d'activer le mode secours : {e}")


# On lance la config dès l'import de ce fichier
configurer_ssl()
