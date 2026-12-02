
import base64
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_PATH = PROJECT_ROOT / "data" / "images" / "page_004_image_104.png"

API_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen2.5vl:3b"


def describe_image():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Image introuvable : {IMAGE_PATH}"
        )

    print("Image :", IMAGE_PATH.name)
    print("Modèle :", MODEL_NAME)
    print("Analyse en cours...\n")

    image_base64 = base64.b64encode(
        IMAGE_PATH.read_bytes()
    ).decode("utf-8")

    prompt = """
Tu es un assistant spécialisé dans l'analyse
d'images provenant de documents scientifiques.

Analyse uniquement le contenu réellement visible.

Structure ta réponse :

1. TYPE DE FIGURE
Identifie la nature de l'illustration.

2. TEXTE VISIBLE
Transcris les titres, légendes, mots et symboles lisibles.

3. COMPOSANTS
Décris les éléments graphiques visibles.

4. ORGANISATION ET CONNEXIONS
Explique leur disposition et les relations représentées.

5. INTERPRÉTATION
Explique le fonctionnement représenté uniquement
si les éléments visibles permettent de le comprendre.

6. DESCRIPTION POUR RAG
Rédige un paragraphe technique autonome
de 60 à 100 mots.

RÈGLES IMPORTANTES :
- Ne suppose jamais que l'image représente un Transformer complet.
- Ne recherche pas obligatoirement un encodeur ou un décodeur.
- Ne mentionne aucun composant absent.
- Ne transforme pas une hypothèse en fait.
- Si le texte est illisible, indique-le.
- Ne répète pas les mêmes informations.
- Si l'image est une partie d'un schéma plus grand,
  précise qu'il s'agit d'un schéma partiel.
"""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False,
        "options": {
    "temperature": 0.0,
    "num_predict": 450,
    "num_ctx": 8192
    }
    }

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=300
        )

        response.raise_for_status()
        result = response.json()

        print("=" * 60)
        print("DESCRIPTION GÉNÉRÉE")
        print("=" * 60)
        print(result.get("response", "Aucune réponse"))

        print("\n" + "=" * 60)
        print("INFORMATIONS TECHNIQUES")
        print("=" * 60)

        print("Modèle :", result.get("model"))
        print("Durée totale (ns) :", result.get("total_duration"))
        print("Durée génération (ns) :", result.get("eval_duration"))
        print("Tokens générés :", result.get("eval_count"))
        print("Raison de fin :", result.get("done_reason"))

    except requests.exceptions.ConnectionError:
        print("ERREUR : serveur Ollama inaccessible.")

    except requests.exceptions.Timeout:
        print("ERREUR : délai d'attente dépassé.")

    except requests.exceptions.HTTPError as error:
        print("ERREUR HTTP :", error)
        print(response.text)


if __name__ == "__main__":
    describe_image()
